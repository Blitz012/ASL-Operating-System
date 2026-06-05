#!/usr/bin/env python3
"""
01_extract_landmarks.py — Real-Time Hand Landmark Extraction & Verification
===========================================================================

Week 1 deliverable for the ASL → macOS command translation system.

This script:
  1. Opens the MacBook FaceTime HD camera via OpenCV.
  2. Runs the MediaPipe *Tasks* HandLandmarker for real-time skeletal tracking.
  3. Normalizes the 21 3D landmarks into a 63-dimension feature vector that is
     INVARIANT to camera distance (scale) and spatial translation.
  4. Renders the live feed with the skeletal overlay and logs the normalized
     vector to the console.
  5. Terminates gracefully when the user presses 'q'.

IMPORTANT — API note:
  The mediapipe build installed in this environment (0.10.35) ships ONLY the
  modern Tasks API (``mediapipe.tasks.python.vision.HandLandmarker``). The
  legacy ``mediapipe.solutions.hands`` convenience API is NOT present, so we use
  the Tasks API directly and load a ``hand_landmarker.task`` model bundle.

The normalization logic lives in ``LandmarkNormalizer`` and is intentionally
pure (NumPy-only, no MediaPipe/OpenCV dependency) so that the bulk-processing
script (``02_process_dataset.py``) can import the *exact same* function and
guarantee feature consistency between training data and live inference.

Run directly for live verification:
    python scripts/01_extract_landmarks.py

Run the math self-test (no camera required):
    python scripts/01_extract_landmarks.py --selftest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# MediaPipe / OpenCV heavy deps are imported lazily inside the classes that need
# them so that importing this module purely for the normalization function (as
# 02_process_dataset.py does) never forces a camera / GUI dependency to load.

# --- Project constants ------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
# The Tasks API requires an on-disk model bundle. Kept out of git via .gitignore
# is unnecessary (it is a redistributable asset), but it lives under models/.
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

# Number of landmarks MediaPipe Hands returns per detected hand.
NUM_LANDMARKS = 21
# Raw normalized-coordinate dimension (21 landmarks x xyz).
COORD_DIM = NUM_LANDMARKS * 3
# MediaPipe landmark index of the wrist, used as the normalization origin.
WRIST_INDEX = 0
# MediaPipe landmark index of the middle-finger MCP (knuckle). The wrist->MCP9
# distance is the palm length — a pose-STABLE anatomical reference used as the
# single uniform-scaling scalar (see LandmarkNormalizer.normalize).
MIDDLE_MCP_INDEX = 9

# --- Engineered geometric features (Week-3 "M black hole" fix) ---------------
# Closed-fist letters (M/N/T/S/A/E) collapse the raw landmark cloud; they differ
# mainly in THUMB placement. We hand-feed the discriminative geometry so a small
# ANE-friendly net cannot ignore it. All distances are computed on the
# palm-length-normalized coords (so they share the model's scale unit); angles
# are scale/rotation invariant by construction.
THUMB_TIP = 4
FINGERTIPS = (4, 8, 12, 16, 20)            # thumb, index, middle, ring, pinky tips
OTHER_TIPS = (8, 12, 16, 20)               # non-thumb fingertips
# (a, b, c): curl angle measured AT joint b, between segments b->a and b->c.
CURL_JOINTS = ((2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
ENGINEERED_DIM = len(OTHER_TIPS) + len(FINGERTIPS) + len(CURL_JOINTS)  # 4+5+5 = 14

# Full model input contract: normalized coords ++ engineered features.
FEATURE_DIM = COORD_DIM + ENGINEERED_DIM   # 63 + 14 = 77

# Default number of hands the DETECTOR is allowed to find. Per the council
# deliberation (one-vs-two hands), we detect up to 2 hands for forward
# compatibility and richer live feedback, while the trained feature vector
# remains one hand until a two-handed dataset/command requirement exists.
DEFAULT_NUM_HANDS = 2


def engineered_features_batch(coords: np.ndarray) -> np.ndarray:
    """Compute the (B, ENGINEERED_DIM) geometric features from normalized coords.

    Args:
        coords: (B, 21, 3) palm-length-normalized landmark coordinates.
    Returns:
        (B, 14) float64: [4 thumb->fingertip dists, 5 fingertip->wrist dists,
        5 finger curl angles].
    """
    eps = 1e-8
    coords = np.asarray(coords, dtype=np.float64)
    thumb = coords[:, THUMB_TIP:THUMB_TIP + 1, :]                 # (B,1,3)
    d_thumb = np.linalg.norm(coords[:, OTHER_TIPS, :] - thumb, axis=2)  # (B,4)
    wrist = coords[:, WRIST_INDEX:WRIST_INDEX + 1, :]            # (B,1,3)
    d_wrist = np.linalg.norm(coords[:, FINGERTIPS, :] - wrist, axis=2)  # (B,5)
    angles = []
    for a, b, c in CURL_JOINTS:
        v1 = coords[:, a] - coords[:, b]
        v2 = coords[:, c] - coords[:, b]
        cos = (v1 * v2).sum(axis=1) / (
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + eps
        )
        angles.append(np.arccos(np.clip(cos, -1.0, 1.0)))
    angles = np.stack(angles, axis=1)                            # (B,5)
    return np.concatenate([d_thumb, d_wrist, angles], axis=1)


def features_from_coords_batch(coords: np.ndarray) -> np.ndarray:
    """Map (B, 21, 3) normalized coords -> (B, FEATURE_DIM) model input vectors."""
    coords = np.asarray(coords, dtype=np.float64)
    b = coords.shape[0]
    flat = coords.reshape(b, COORD_DIM)
    return np.concatenate([flat, engineered_features_batch(coords)], axis=1)


def augment_coords_batch(
    coords: np.ndarray,
    rng,
    max_deg: float = 15.0,
    xy_jitter: float = 0.01,
    z_jitter: float = 0.02,
) -> np.ndarray:
    """Augment normalized coords in-place-safe (returns a new array).

    Folds in the *intent* of the rejected standalone fixes:
      * #1 rotational tilt -> random in-plane rotation about the wrist origin
        (valid in normalized space: rotation commutes with uniform scaling, and
        the wrist sits at the origin, so MCP9 stays at radius 1).
      * #4 unstable Z       -> larger Gaussian jitter on Z than on X/Y, teaching
        the model that depth is noisy rather than deleting it.
    Args:
        coords: (B, 21, 3) normalized coords.
        rng:    a numpy Generator.
    """
    coords = np.asarray(coords, dtype=np.float64)
    out = coords.copy()
    b = out.shape[0]
    theta = np.deg2rad(rng.uniform(-max_deg, max_deg, size=b))
    cos, sin = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x, y = out[:, :, 0].copy(), out[:, :, 1].copy()
    out[:, :, 0] = x * cos - y * sin
    out[:, :, 1] = x * sin + y * cos
    out[:, :, :2] += rng.normal(0.0, xy_jitter, size=out[:, :, :2].shape)
    out[:, :, 2] += rng.normal(0.0, z_jitter, size=out[:, :, 2].shape)
    return out
# Default number of hands the DETECTOR is allowed to find. Per the council
# deliberation (one-vs-two hands), we detect up to 2 hands for forward
# compatibility and richer live feedback, while the trained feature vector
# remains one 63-D hand until a two-handed dataset/command requirement exists.
DEFAULT_NUM_HANDS = 2


def canonical_hand_order(hand_landmarks_list):
    """Return indices of detected hands sorted by wrist x-coordinate (ascending).

    MediaPipe returns hands in arbitrary detection order, and its handedness
    label is a soft prediction that flips under mirroring/occlusion. Sorting by
    the geometric wrist x-position gives a *deterministic*, mirror-robust slot
    assignment that is consistent between the (un-mirrored) dataset images and
    live capture — slot 0 == left-most hand in the un-mirrored frame.
    """
    return sorted(
        range(len(hand_landmarks_list)),
        key=lambda i: hand_landmarks_list[i][WRIST_INDEX].x,
    )

# Canonical MediaPipe 21-landmark hand skeleton edges. Hardcoded because the
# stripped Tasks-only build does not bundle the legacy drawing utilities.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
)


class LandmarkNormalizer:
    """Pure mathematical normalization of MediaPipe hand landmarks.

    The transform produces a feature vector that is invariant to:
      * Translation — where the hand sits in the frame (we re-center on wrist).
      * Scale        — how close the hand is to the camera (we divide by a
                       single pose-stable scalar: the palm length).

    Scaling is UNIFORM (isotropic): every x/y/z is divided by the SAME scalar —
    the wrist -> middle-finger-MCP (landmark 0 -> 9) Euclidean distance — so the
    hand's aspect ratio (tall 'W' vs compact 'O') is preserved exactly.

    Why the palm length and not the max landmark distance: the palm (wrist->MCP9)
    is roughly constant regardless of finger pose, so it is a stable unit. Using
    the *max* landmark distance instead couples the scale to whichever finger is
    most extended, which shrinks tall gestures more than compact ones and can
    make distinct signs (e.g. 'W' vs 'O') collapse toward each other.

    The resulting 63-D vector therefore encodes *pose/shape* only, which is the
    signal we want to learn from for ASL classification.
    """

    EPSILON: float = 1e-8  # Guards against division-by-zero for degenerate hands.

    @staticmethod
    def to_array(landmarks) -> np.ndarray:
        """Convert various landmark representations to an (21, 3) float array.

        Accepts:
          * A legacy MediaPipe ``NormalizedLandmarkList`` (has ``.landmark``).
          * A Tasks-API list of landmark objects (each with ``.x/.y/.z``).
          * A pre-built NumPy array / nested sequence of shape (21, 3).
        """
        if hasattr(landmarks, "landmark"):          # legacy list wrapper
            seq = landmarks.landmark
        elif (
            isinstance(landmarks, (list, tuple))
            and len(landmarks) > 0
            and hasattr(landmarks[0], "x")
        ):                                          # Tasks-API landmark list
            seq = landmarks
        else:                                       # array-like
            pts = np.asarray(landmarks, dtype=np.float64)
            if pts.shape != (NUM_LANDMARKS, 3):
                raise ValueError(
                    f"Expected ({NUM_LANDMARKS}, 3) array; got {pts.shape}."
                )
            return pts

        pts = np.array([[lm.x, lm.y, lm.z] for lm in seq], dtype=np.float64)
        if pts.shape != (NUM_LANDMARKS, 3):
            raise ValueError(
                f"Expected {NUM_LANDMARKS} landmarks; got {pts.shape[0]}."
            )
        return pts

    @classmethod
    def normalize(cls, landmarks) -> np.ndarray:
        """Return a translation- and scale-invariant 63-D feature vector.

        Steps:
          1. Translate: subtract the wrist coordinate so the wrist sits at the
             origin. This removes absolute position in the frame.
          2. Scale (UNIFORM): compute ONE scalar — the Euclidean distance from
             the wrist (landmark 0) to the middle-finger MCP (landmark 9), i.e.
             the palm length — and divide ALL x/y/z by it. A single divisor
             preserves the hand's aspect ratio; the MCP joint ends up at radius
             1.0 and fingertips extend beyond it for tall gestures.
          3. Flatten the (21, 3) array row-major into a length-63 vector.

        Args:
            landmarks: legacy/Tasks landmark list or (21, 3) array-like.

        Returns:
            np.ndarray of shape (63,), dtype float64.
        """
        pts = cls.to_array(landmarks)

        # 1. Translation invariance — re-center on the wrist.
        centered = pts - pts[WRIST_INDEX]

        # 2. Uniform scale invariance — divide every coordinate by the SINGLE
        #    palm-length scalar (wrist -> middle-finger MCP). Isotropic scaling
        #    keeps the aspect ratio intact, and the palm reference is stable
        #    across finger poses (unlike max-distance scaling).
        scale = np.linalg.norm(centered[MIDDLE_MCP_INDEX])
        normalized = centered / (scale + cls.EPSILON)

        # 3. Flatten to the canonical 63-D coordinate vector.
        return normalized.flatten()

    @classmethod
    def extract_features(cls, landmarks) -> np.ndarray:
        """Return the FULL model input vector for one hand: coords ++ engineered.

        Shape (FEATURE_DIM,) == (77,). This is what 02 (training) and 04 (live
        inference) feed the model — defined ONCE here to guarantee parity.
        """
        coords = cls.normalize(landmarks).reshape(1, NUM_LANDMARKS, 3)
        return features_from_coords_batch(coords)[0]

    @classmethod
    def selftest(cls) -> bool:
        """Verify the normalization is truly translation- & scale-invariant.

        Builds a synthetic hand, then applies an arbitrary translation and
        uniform scaling. A correct normalizer must yield an identical vector.
        Also exercises the Tasks-API landmark-object code path with mock objects.
        """
        rng = np.random.default_rng(seed=42)
        base = rng.standard_normal((NUM_LANDMARKS, 3))
        base[WRIST_INDEX] = 0.0  # plausible wrist origin

        translation = np.array([0.37, -0.12, 0.05])
        scale_factor = 3.5
        transformed = base * scale_factor + translation

        v_base = cls.normalize(base)
        v_transformed = cls.normalize(transformed)

        # Mock Tasks-API landmark objects to verify the object code path.
        class _LM:
            __slots__ = ("x", "y", "z")
            def __init__(self, x, y, z):
                self.x, self.y, self.z = x, y, z
        mock_list = [_LM(*row) for row in base]
        v_objpath = cls.normalize(mock_list)

        ok_shape = v_base.shape == (COORD_DIM,)
        ok_invariant = np.allclose(v_base, v_transformed, atol=1e-9)
        ok_objpath = np.allclose(v_base, v_objpath, atol=1e-12)
        # Under uniform palm-length scaling, the middle-finger MCP (landmark 9)
        # must sit at exactly radius 1.0 (it IS the scale reference).
        pts_norm = v_base.reshape(NUM_LANDMARKS, 3)
        mcp_radius = np.linalg.norm(pts_norm[MIDDLE_MCP_INDEX])
        ok_unit = np.isclose(mcp_radius, 1.0, atol=1e-9)
        # Aspect-ratio preservation: scaling a hand taller along y must change
        # the normalized vector (an aspect-ratio-destroying scheme would not).
        tall = base.copy()
        tall[:, 1] *= 2.0          # stretch vertically
        ok_aspect = not np.allclose(cls.normalize(tall), v_base, atol=1e-6)

        # Full feature vector (coords ++ engineered) and single/batch parity.
        feat = cls.extract_features(base)
        ok_feat = feat.shape == (FEATURE_DIM,)
        coords1 = v_base.reshape(1, NUM_LANDMARKS, 3)
        ok_parity = np.allclose(feat, features_from_coords_batch(coords1)[0], atol=1e-12)
        # In-plane rotation augmentation must NOT change the engineered features
        # (distances/angles are rotation-invariant) -> proves engineered signal
        # is orientation-robust by construction.
        rng2 = np.random.default_rng(7)
        rot = augment_coords_batch(coords1, rng2, max_deg=15.0, xy_jitter=0.0, z_jitter=0.0)
        eng_base = engineered_features_batch(coords1)[0]
        eng_rot = engineered_features_batch(rot)[0]
        ok_roteng = np.allclose(eng_base, eng_rot, atol=1e-9)

        print("[selftest] coord shape == 63          :", v_base.shape,
              "OK" if ok_shape else "FAIL")
        print("[selftest] translation+scale invariant:",
              "OK" if ok_invariant else "FAIL",
              f"(max abs diff = {np.abs(v_base - v_transformed).max():.2e})")
        print("[selftest] Tasks-object code path     :",
              "OK" if ok_objpath else "FAIL")
        print("[selftest] MCP9 radius == 1.0         :",
              f"{mcp_radius:.6f}", "OK" if ok_unit else "FAIL")
        print("[selftest] aspect ratio preserved     :",
              "OK" if ok_aspect else "FAIL")
        print("[selftest] full feature dim == 77     :", feat.shape,
              "OK" if ok_feat else "FAIL")
        print("[selftest] single/batch parity        :",
              "OK" if ok_parity else "FAIL")
        print("[selftest] engineered rot-invariant   :",
              "OK" if ok_roteng else "FAIL")

        return (ok_shape and ok_invariant and ok_objpath and ok_unit
                and ok_aspect and ok_feat and ok_parity and ok_roteng)


class RealTimeLandmarkExtractor:
    """Captures webcam frames, tracks a hand, and logs normalized features.

    Context-managed so the camera and HandLandmarker graph are always released
    cleanly, even on exceptions.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        camera_index: int = 0,
        max_num_hands: int = DEFAULT_NUM_HANDS,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        window_name: str = "ASL-OS | Real-Time Landmarks (press 'q' to quit)",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise RuntimeError(
                f"HandLandmarker model not found at {self.model_path}. "
                "Download it with:\n  curl -sSL -o models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )
        self.camera_index = camera_index
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.window_name = window_name

        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._cv2 = cv2
        self._mp = mp
        self._vision = vision
        self._BaseOptions = BaseOptions

        self.cap = None
        self.landmarker = None
        self._frame_idx = 0

    # --- Resource lifecycle -------------------------------------------------
    def __enter__(self) -> "RealTimeLandmarkExtractor":
        cv2 = self._cv2
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(
                f"Unable to open camera index {self.camera_index}. On macOS, "
                "grant Camera permission to your terminal/IDE in "
                "System Settings > Privacy & Security > Camera."
            )

        options = self._vision.HandLandmarkerOptions(
            base_options=self._BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=self._vision.RunningMode.VIDEO,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self.landmarker = self._vision.HandLandmarker.create_from_options(options)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    def release(self) -> None:
        """Release the camera and HandLandmarker, and close all windows."""
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._cv2.destroyAllWindows()

    # --- Rendering ----------------------------------------------------------
    def _draw_skeleton(self, frame, landmarks, mirror_x: bool = True) -> None:
        """Draw the 21-point hand skeleton onto a BGR frame.

        Detection runs on the un-mirrored frame, but we display a mirrored
        ('selfie') view, so landmark x must be flipped (x_disp = w - x) to land
        on the right pixels.
        """
        cv2 = self._cv2
        h, w = frame.shape[:2]
        pts = [
            ((w - int(lm.x * w)) if mirror_x else int(lm.x * w), int(lm.y * h))
            for lm in landmarks
        ]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
        for (x, y) in pts:
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    # --- Main loop ----------------------------------------------------------
    def run(self) -> None:
        """Run the live capture/render/log loop until 'q' is pressed."""
        cv2 = self._cv2
        mp = self._mp
        print("[live] Camera opened. Show a hand to the FaceTime HD camera.")
        print("[live] Press 'q' in the video window to quit.\n")
        np.set_printoptions(precision=3, suppress=True, linewidth=200)

        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("[live] Dropped frame; retrying...", file=sys.stderr)
                continue

            # Detect on the UN-mirrored frame so handedness/ordering match the
            # (un-mirrored) dataset; mirror only the display for a natural view.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            display = cv2.flip(frame, 1)

            # VIDEO mode needs a strictly-increasing millisecond timestamp.
            self._frame_idx += 1
            timestamp_ms = self._frame_idx * 33  # ~30 fps cadence
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

            hands = result.hand_landmarks or []
            if hands:
                # Deterministic, mirror-robust slot order (slot 0 == left-most).
                order = canonical_hand_order(hands)
                for slot, idx in enumerate(order):
                    hand_landmarks = hands[idx]
                    self._draw_skeleton(display, hand_landmarks, mirror_x=True)
                    vector = LandmarkNormalizer.normalize(hand_landmarks)
                    # Handedness label (as predicted on the un-mirrored frame).
                    side = "?"
                    if result.handedness and idx < len(result.handedness):
                        side = result.handedness[idx][0].category_name
                    print(f"[hand slot={slot} side={side} dim={vector.shape[0]}] "
                          f"{vector}")
                cv2.putText(display, f"{len(hands)} HAND(S) DETECTED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(display, "no hand", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow(self.window_name, display)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                print("\n[live] 'q' pressed — shutting down.")
                break


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selftest", action="store_true",
        help="Run the normalization math self-test and exit (no camera).",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index to open (default: 0 = FaceTime HD).",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH,
        help="Path to the hand_landmarker.task bundle.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    if args.selftest:
        print("Running LandmarkNormalizer self-test...\n")
        passed = LandmarkNormalizer.selftest()
        print("\nSELF-TEST:", "PASSED" if passed else "FAILED")
        return 0 if passed else 1

    try:
        with RealTimeLandmarkExtractor(
            model_path=args.model, camera_index=args.camera
        ) as extractor:
            extractor.run()
    except KeyboardInterrupt:
        print("\n[live] Interrupted by user.")
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
