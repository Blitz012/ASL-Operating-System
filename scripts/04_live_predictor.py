#!/usr/bin/env python3
"""
04_live_predictor.py — Real-Time ASL Inference (Camera -> Core ML)
==================================================================

Week 3 deliverable for the ASL -> macOS command translation system.

This script bridges the live FaceTime HD camera with the trained Core ML
classifier produced in Week 2:

  1. Model Loading
       - Loads processed_data/ASLClassifier.mlpackage via coremltools.
       - Loads processed_data/label_map.json (authoritative class schema).
  2. Frame Processing & Inference
       - Captures frames with OpenCV, tracks a hand with MediaPipe HandLandmarker
         (Tasks API, VIDEO mode).
       - Extracts the 63-D wrist-normalized landmark vector using the EXACT
         spatial-invariance function from Week 1 (imported from
         01_extract_landmarks.py — single source of truth, guarantees the live
         feature matches the training feature).
       - Formats the vector into the model's [1, 63] float32 input and runs the
         coremltools prediction.
  3. Visual Feedback
       - Renders the camera feed with the skeletal overlay.
       - Overlays the predicted character + confidence in the upper-left corner.
       - Graceful exit on 'q'.

Consistency notes (must match Week 1 / Week 2 exactly):
  - Detection runs on the UN-mirrored frame; only the display is mirrored. This
    keeps handedness/ordering identical to the (un-mirrored) training images.
  - When >1 hand is detected, the primary hand is the canonical slot-0 (left-most
    wrist), the same selection used by 02_process_dataset.py.

Usage:
    python scripts/04_live_predictor.py
    python scripts/04_live_predictor.py --camera 0 --min-confidence 0.6
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"

DEFAULT_COREML_PATH = PROCESSED_DIR / "ASLClassifier.mlpackage"
DEFAULT_LABEL_MAP_PATH = PROCESSED_DIR / "label_map.json"

# Core ML I/O names (see 03_train_model.py ClassifierConfig export).
INPUT_NAME = "landmarks"
OUTPUT_LABEL_NAME = "classLabel"
OUTPUT_PROBS_NAME = "classLabel_probs"


def _load_from_script1():
    """Import shared landmark utilities from 01_extract_landmarks.py via importlib.

    The sibling filename starts with a digit (invalid identifier) so it cannot be
    imported normally. Script 1 guards its camera loop behind ``__main__`` so this
    load is side-effect free.

    Returns a dict of the symbols we need.
    """
    src = SCRIPT_DIR / "01_extract_landmarks.py"
    if not src.exists():
        raise FileNotFoundError(f"Cannot find sibling script: {src}")
    spec = importlib.util.spec_from_file_location("extract_landmarks", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return {
        "LandmarkNormalizer": module.LandmarkNormalizer,
        "FEATURE_DIM": module.FEATURE_DIM,
        "DEFAULT_MODEL_PATH": module.DEFAULT_MODEL_PATH,
        "DEFAULT_NUM_HANDS": module.DEFAULT_NUM_HANDS,
        "canonical_hand_order": module.canonical_hand_order,
        "HAND_CONNECTIONS": module.HAND_CONNECTIONS,
    }


class LiveASLPredictor:
    """Camera -> MediaPipe -> Core ML real-time ASL character predictor."""

    def __init__(
        self,
        coreml_path: Path = DEFAULT_COREML_PATH,
        label_map_path: Path = DEFAULT_LABEL_MAP_PATH,
        hand_model_path: Optional[Path] = None,
        camera_index: int = 0,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        min_confidence: float = 0.5,
        min_margin: float = 0.15,
        smooth_window: int = 7,
        window_name: str = "ASL-OS | Live Predictor (press 'q' to quit)",
    ) -> None:
        self.coreml_path = Path(coreml_path)
        self.label_map_path = Path(label_map_path)
        self.camera_index = camera_index
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        # Abstain gates (kill the "confident black hole" UX):
        #   min_confidence — top-1 probability floor
        #   min_margin     — required gap between top-1 and top-2 probability
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        # Temporal smoothing: average class probabilities over the last N frames
        # so a single jittery frame can't flip the displayed letter.
        self.smooth_window = max(1, int(smooth_window))
        from collections import deque
        self._prob_history = deque(maxlen=self.smooth_window)
        self.window_name = window_name

        # --- Shared Week-1 landmark utilities (single source of truth) -------
        shared = _load_from_script1()
        self._normalizer = shared["LandmarkNormalizer"]
        self._feature_dim = shared["FEATURE_DIM"]
        self._canonical_hand_order = shared["canonical_hand_order"]
        self._hand_connections = shared["HAND_CONNECTIONS"]
        self._num_hands = shared["DEFAULT_NUM_HANDS"]
        self.hand_model_path = (
            Path(hand_model_path) if hand_model_path else Path(shared["DEFAULT_MODEL_PATH"])
        )

        # --- Block 1: Model + label map loading -----------------------------
        self._load_label_map()
        self._load_coreml()

        # --- Heavy deps (lazy) ----------------------------------------------
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._cv2 = cv2
        self._mp = mp
        self._vision = vision
        self._BaseOptions = BaseOptions

        if not self.hand_model_path.exists():
            raise RuntimeError(
                f"HandLandmarker model not found at {self.hand_model_path}. "
                "Download it with:\n  curl -sSL -o models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )

        self.cap = None
        self.landmarker = None
        self._frame_idx = 0

    # --- Block 1 helpers ----------------------------------------------------
    def _load_label_map(self) -> None:
        if not self.label_map_path.exists():
            raise FileNotFoundError(
                f"label_map.json not found at {self.label_map_path}. "
                "Run scripts/03_train_model.py first."
            )
        with open(self.label_map_path) as fh:
            self.label_map = json.load(fh)
        self.classes = list(self.label_map.get("classes_in_index_order", []))
        # int->label map with string keys in JSON; normalize to int keys.
        self.int_to_label: Dict[int, str] = {
            int(k): str(v) for k, v in self.label_map.get("int_to_label", {}).items()
        }
        print(f"[model] label map: {len(self.classes)} classes loaded "
              f"from {self.label_map_path.name}")

    def _load_coreml(self) -> None:
        import coremltools as ct  # lazy: heavy import

        if not self.coreml_path.exists():
            raise FileNotFoundError(
                f"Core ML package not found at {self.coreml_path}. "
                "Run scripts/03_train_model.py first."
            )
        self.model = ct.models.MLModel(str(self.coreml_path))
        # Cross-check the model's class set against the label map (catch drift).
        model_classes = self.model.user_defined_metadata.get("classes", "")
        if model_classes:
            mc = model_classes.split(",")
            if self.classes and mc != [str(c) for c in self.classes]:
                print("[warn] model class list differs from label_map.json "
                      "ordering; using the model's embedded labels for output.",
                      file=sys.stderr)
        print(f"[model] Core ML model loaded from {self.coreml_path.name}")

    # --- Resource lifecycle -------------------------------------------------
    def __enter__(self) -> "LiveASLPredictor":
        cv2 = self._cv2
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(
                f"Unable to open camera index {self.camera_index}. On macOS, "
                "grant Camera permission to your terminal/IDE in "
                "System Settings > Privacy & Security > Camera."
            )
        options = self._vision.HandLandmarkerOptions(
            base_options=self._BaseOptions(model_asset_path=str(self.hand_model_path)),
            running_mode=self._vision.RunningMode.VIDEO,
            num_hands=self._num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self.landmarker = self._vision.HandLandmarker.create_from_options(options)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    def release(self) -> None:
        """Release the camera + HandLandmarker and close all windows."""
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._cv2.destroyAllWindows()

    # --- Block 2: inference -------------------------------------------------
    def predict_probs(self, hand_landmarks) -> Dict[str, float]:
        """Run one hand through the model; return the raw {label: prob} dict.

        Builds the FULL feature vector (63 coords + 14 engineered) via the shared
        01 extractor, so train/inference features are identical by construction.
        """
        feat = self._normalizer.extract_features(hand_landmarks)   # (77,) float64
        x = feat.reshape(1, self._feature_dim).astype(np.float32)
        out = self.model.predict({INPUT_NAME: x})
        return out.get(OUTPUT_PROBS_NAME, {}) or {}

    def _smoothed_decision(self, probs: Dict[str, float]):
        """Average probs over the recent window and apply abstain gates.

        Returns (label_or_None, confidence, gated_bool). label is None only when
        there is no history yet; gated=True means below confidence/margin floor.
        """
        self._prob_history.append(probs)
        # Mean probability per class across the window.
        agg: Dict[str, float] = {}
        for frame_probs in self._prob_history:
            for k, v in frame_probs.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        n = len(self._prob_history)
        for k in agg:
            agg[k] /= n
        if not agg:
            return None, 0.0, True
        ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_p = ranked[0]
        second_p = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_p - second_p
        gated = (top_p < self.min_confidence) or (margin < self.min_margin)
        return top_label, top_p, gated

    def reset_smoothing(self) -> None:
        self._prob_history.clear()

    # --- Block 3: rendering -------------------------------------------------
    def _draw_skeleton(self, frame, landmarks) -> None:
        """Draw the 21-point skeleton onto the mirrored display frame."""
        cv2 = self._cv2
        h, w = frame.shape[:2]
        pts = [(w - int(lm.x * w), int(lm.y * h)) for lm in landmarks]  # mirror x
        for a, b in self._hand_connections:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
        for (x, y) in pts:
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    def _draw_hud(self, frame, label: Optional[str], confidence: float,
                  has_hand: bool, gated: bool) -> None:
        """Overlay the (smoothed, gated) prediction in the upper-left corner."""
        cv2 = self._cv2
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        if not has_hand:
            cv2.putText(frame, "No hand detected", (12, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            return
        if label is None:
            cv2.putText(frame, "...", (12, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
            return
        if gated:
            # Below confidence/margin floor -> abstain rather than guess 'M'.
            cv2.putText(frame, f"? (uncertain {confidence*100:.0f}%)", (12, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
            return
        cv2.putText(frame, f"{label}   {confidence*100:5.1f}%", (12, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

    # --- Main loop ----------------------------------------------------------
    def run(self) -> None:
        cv2 = self._cv2
        mp = self._mp
        print("[live] Camera opened. Show a hand to the FaceTime HD camera.")
        print("[live] Press 'q' in the video window to quit.\n")

        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("[live] Dropped frame; retrying...", file=sys.stderr)
                continue

            # Detect on the un-mirrored frame; mirror only the display.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            display = cv2.flip(frame, 1)

            self._frame_idx += 1
            timestamp_ms = self._frame_idx * 33  # ~30 fps cadence

            label: Optional[str] = None
            confidence = 0.0
            has_hand = False
            gated = True
            try:
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
                hands = result.hand_landmarks or []
                if hands:
                    has_hand = True
                    # Primary hand == canonical slot 0 (left-most wrist).
                    primary = self._canonical_hand_order(hands)[0]
                    hand_landmarks = hands[primary]
                    self._draw_skeleton(display, hand_landmarks)
                    probs = self.predict_probs(hand_landmarks)
                    label, confidence, gated = self._smoothed_decision(probs)
                else:
                    # No hand -> decay the smoothing buffer so stale predictions
                    # don't linger on screen.
                    self.reset_smoothing()
            except Exception as exc:  # noqa: BLE001 — never crash the live loop.
                print(f"[error] inference failed on this frame: {exc}",
                      file=sys.stderr)
                label, confidence, gated = None, 0.0, True

            self._draw_hud(display, label, confidence, has_hand, gated)
            cv2.imshow(self.window_name, display)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                print("\n[live] 'q' pressed — shutting down.")
                break


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=0,
                   help="Camera index (default: 0 = FaceTime HD).")
    p.add_argument("--model", type=Path, default=DEFAULT_COREML_PATH,
                   help="Path to ASLClassifier.mlpackage.")
    p.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP_PATH,
                   help="Path to label_map.json.")
    p.add_argument("--hand-model", type=Path, default=None,
                   help="Path to hand_landmarker.task (default: shared models/).")
    p.add_argument("--min-confidence", type=float, default=0.5,
                   help="Abstain when smoothed top-1 probability is below this.")
    p.add_argument("--min-margin", type=float, default=0.15,
                   help="Abstain when top1-top2 probability gap is below this.")
    p.add_argument("--smooth-window", type=int, default=7,
                   help="Frames to average for temporal smoothing (1 = off).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        with LiveASLPredictor(
            coreml_path=args.model,
            label_map_path=args.label_map,
            hand_model_path=args.hand_model,
            camera_index=args.camera,
            min_confidence=args.min_confidence,
            min_margin=args.min_margin,
            smooth_window=args.smooth_window,
        ) as predictor:
            predictor.run()
    except KeyboardInterrupt:
        print("\n[live] Interrupted by user.")
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
