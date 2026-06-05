#!/usr/bin/env python3
"""
02_process_dataset.py — Bulk Feature Extraction for the ASL-HG Dataset
======================================================================

Week 1 deliverable for the ASL → macOS command translation system.

This script walks the locally-staged ASL-HG dataset under ``data/``, runs every
image through the MediaPipe Tasks HandLandmarker (IMAGE mode), extracts the
*exact same* normalized 63-D feature vector used by the real-time script, maps
it to the alphanumeric label encoded by its parent folder name, and aggregates
everything into a single compressed NumPy archive under ``processed_data/``.

Feature consistency is guaranteed by importing ``LandmarkNormalizer`` directly
from ``01_extract_landmarks.py`` rather than re-implementing the math. Because
that filename begins with a digit (an invalid Python identifier), it cannot be
imported with a normal ``import`` statement; we load it explicitly via
``importlib`` (see ``_load_from_script1``).

Expected dataset layout (each leaf folder name == its class label):

    data/
        A/  img001.jpg  img002.jpg ...
        B/  ...
        9/  ...

Usage:
    python scripts/02_process_dataset.py
    python scripts/02_process_dataset.py --data-dir data --out processed_data/asl_hg_features.npz
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def _load_from_script1():
    """Import shared symbols from 01_extract_landmarks.py via importlib.

    The sibling script's name starts with a digit, so it is not a valid module
    identifier for a plain ``import``. We therefore load it from its file path.
    Script 1 guards its camera loop behind ``if __name__ == '__main__'``, so this
    import is side-effect free (no camera/GUI initialization).

    Returns:
        a tuple of (LandmarkNormalizer, FEATURE_DIM, DEFAULT_MODEL_PATH,
        DEFAULT_NUM_HANDS, canonical_hand_order).
    """
    src = SCRIPT_DIR / "01_extract_landmarks.py"
    if not src.exists():
        raise FileNotFoundError(f"Cannot find sibling script: {src}")

    spec = importlib.util.spec_from_file_location("extract_landmarks", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return (
        module.LandmarkNormalizer,
        module.COORD_DIM,
        module.FEATURE_DIM,
        module.DEFAULT_MODEL_PATH,
        module.DEFAULT_NUM_HANDS,
        module.canonical_hand_order,
    )


# Bumped whenever the on-disk .npz contract changes, so downstream loaders can
# branch safely.
#   v1 = original 63-D one-hand archive (no version field)
#   v2 = + splits/schema_version, palm-length normalization
#   v3 = store 'coords' (63-D normalized) for on-the-fly augmentation in 03;
#        engineered features (-> 77-D) are derived downstream, not stored here.
SCHEMA_VERSION = "asl-hg/onehand-coords63/v3"


class DatasetProcessor:
    """Processes an image-folder dataset into a normalized feature matrix."""

    def __init__(
        self,
        data_dir: Path,
        model_path: Path = None,
        max_num_hands: int = None,
        min_detection_confidence: float = 0.5,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.min_detection_confidence = min_detection_confidence

        (
            self.normalizer,
            self.coord_dim,
            self.feature_dim,
            default_model,
            default_num_hands,
            self._canonical_hand_order,
        ) = _load_from_script1()
        # Detector finds up to N hands (default 2, per the council decision),
        # but we still emit a single 63-D primary-hand vector for the model.
        self.max_num_hands = (
            max_num_hands if max_num_hands is not None else default_num_hands
        )
        self.model_path = Path(model_path) if model_path else Path(default_model)
        if not self.model_path.exists():
            raise RuntimeError(
                f"HandLandmarker model not found at {self.model_path}. "
                "Download it with:\n  curl -sSL -o models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )

        # Lazy heavy imports.
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._cv2 = cv2
        self._mp = mp
        self._vision = vision
        self._BaseOptions = BaseOptions

        self.stats = {
            "images_seen": 0,
            "no_hand": 0,
            "decode_error": 0,
            "processed": 0,
        }

    # --- Detector lifecycle -------------------------------------------------
    def _make_landmarker(self):
        options = self._vision.HandLandmarkerOptions(
            base_options=self._BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=self._vision.RunningMode.IMAGE,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
        )
        return self._vision.HandLandmarker.create_from_options(options)

    # --- Discovery ----------------------------------------------------------
    @staticmethod
    def _dir_has_images(d: Path) -> bool:
        """True if ``d`` directly contains at least one image file."""
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                return True
        return False

    def discover_label_dirs(self) -> List[Path]:
        """Return the *leaf* label directories — those that DIRECTLY contain images.

        This is robust to both dataset layouts:
          * flat:  data/<LABEL>/*.jpg                 -> label == <LABEL>
          * split: data/<split>/<LABEL>/*.jpg         -> label == <LABEL>, split == <split>

        Using leaf dirs (rather than data/'s immediate children) prevents the
        bug where 'train'/'test' split folders were mistaken for class labels.
        """
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.data_dir}")
        leaves = [
            p for p in self.data_dir.rglob("*")
            if p.is_dir() and self._dir_has_images(p)
        ]
        return sorted(leaves, key=lambda p: str(p).lower())

    def _label_and_split(self, label_dir: Path) -> Tuple[str, str]:
        """Derive (label, split) from a leaf directory path.

        label == directory name; split == first path component under data_dir
        when the layout is nested (e.g. 'train'/'test'), else 'all'.
        """
        label = label_dir.name
        parts = label_dir.relative_to(self.data_dir).parts
        split = parts[0] if len(parts) >= 2 else "all"
        return label, split

    @staticmethod
    def _iter_images(label_dir: Path):
        """Yield image file paths DIRECTLY inside a leaf label directory."""
        for path in sorted(label_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path

    # --- Core processing ----------------------------------------------------
    def process(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the full extraction. Returns (features, labels, splits).

        features: shape (N, feature_dim) float32
        labels:   shape (N,) str  — the class character (e.g. 'A', '7')
        splits:   shape (N,) str  — 'train'/'test' (or 'all' for flat layouts)
        """
        label_dirs = self.discover_label_dirs()
        if not label_dirs:
            print(
                f"[warn] No label subfolders found in '{self.data_dir}'. "
                "The ASL-HG dataset does not appear to be staged. "
                "An empty dataset will be produced.",
                file=sys.stderr,
            )

        features: List[np.ndarray] = []
        labels: List[str] = []
        splits: List[str] = []

        landmarker = self._make_landmarker()
        try:
            for label_dir in label_dirs:
                label, split = self._label_and_split(label_dir)
                count_for_label = 0
                for img_path in self._iter_images(label_dir):
                    self.stats["images_seen"] += 1
                    vector = self._process_one(landmarker, img_path)
                    if vector is None:
                        continue
                    features.append(vector)
                    labels.append(label)
                    splits.append(split)
                    count_for_label += 1
                    self.stats["processed"] += 1
                print(f"[{split}/{label}] extracted {count_for_label} vectors")
        finally:
            landmarker.close()

        if features:
            x = np.vstack(features).astype(np.float32)
        else:
            x = np.empty((0, self.coord_dim), dtype=np.float32)
        y = np.asarray(labels, dtype="<U16")
        s = np.asarray(splits, dtype="<U16")
        return x, y, s

    def _process_one(self, landmarker, img_path: Path):
        """Decode one image, detect a hand, return its 63-D vector or None.

        Robust to: unreadable/corrupt files (decode_error) and images where no
        hand is confidently detected (no_hand).
        """
        cv2 = self._cv2
        mp = self._mp
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                self.stats["decode_error"] += 1
                print(f"[skip] Could not decode image: {img_path}", file=sys.stderr)
                return None

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            if not result.hand_landmarks:
                self.stats["no_hand"] += 1
                return None

            # The detector may return up to `max_num_hands`. Select the primary
            # hand deterministically (left-most wrist == canonical slot 0) so the
            # one-handed feature is consistent with the live pipeline, rather
            # than relying on arbitrary detection order.
            primary = self._canonical_hand_order(result.hand_landmarks)[0]
            hand_landmarks = result.hand_landmarks[primary]
            vector = self.normalizer.normalize(hand_landmarks)

            if vector.shape[0] != self.coord_dim:
                print(
                    f"[skip] Unexpected vector dim {vector.shape[0]} for {img_path}",
                    file=sys.stderr,
                )
                return None
            return vector.astype(np.float32)

        except Exception as exc:  # noqa: BLE001 — keep bulk job resilient.
            self.stats["decode_error"] += 1
            print(f"[error] {img_path}: {exc}", file=sys.stderr)
            return None

    # --- Persistence --------------------------------------------------------
    def save(
        self,
        out_path: Path,
        coords: np.ndarray,
        labels: np.ndarray,
        splits: np.ndarray = None,
    ) -> None:
        """Save normalized COORDS + labels (+ optional split) to a .npz archive.

        We store the 63-D palm-length-normalized coordinates (NOT the final
        77-D feature vector) so that 03_train_model.py can apply per-epoch
        augmentation in coordinate space and then derive the engineered features
        — keeping a single feature definition (in 01) for train and inference.

        Council decision (one-vs-two hands) still holds: we do NOT persist a
        second hand; the ASL-HG source images remain on disk so extraction is
        fully reproducible. A `schema_version` field lets loaders branch safely.
        """
        # Guard: stored array must be the 63-D coordinate block.
        assert coords.shape[1] == self.coord_dim, (
            f"coord width {coords.shape[1]} != COORD_DIM {self.coord_dim}"
        )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        classes = np.unique(labels)
        arrays = dict(
            coords=coords,
            labels=labels,
            classes=classes,
            coord_dim=np.int64(self.coord_dim),
            feature_dim=np.int64(self.feature_dim),   # full model input (77)
            schema_version=np.asarray(SCHEMA_VERSION),
            max_num_hands_detected=np.int64(self.max_num_hands),
        )
        if splits is not None:
            arrays["splits"] = splits
        np.savez_compressed(out_path, **arrays)
        print(f"\n[saved] {out_path}")
        print(f"        schema_version : {SCHEMA_VERSION}")
        print(f"        coords shape   : {coords.shape}  (model input dim: {self.feature_dim})")
        print(f"        labels shape   : {labels.shape}")
        print(f"        num classes    : {classes.shape[0]} -> {list(classes)}")
        if splits is not None:
            uniq, counts = np.unique(splits, return_counts=True)
            print(f"        splits         : {dict(zip(uniq.tolist(), counts.tolist()))}")

    def print_summary(self) -> None:
        s = self.stats
        print("\n===== PROCESSING SUMMARY =====")
        print(f"  images seen      : {s['images_seen']}")
        print(f"  vectors extracted: {s['processed']}")
        print(f"  no hand detected : {s['no_hand']}")
        print(f"  decode/errors    : {s['decode_error']}")
        if s["images_seen"]:
            rate = 100.0 * s["processed"] / s["images_seen"]
            print(f"  extraction rate  : {rate:.1f}%")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "data",
        help="Root dataset directory (default: <project>/data).",
    )
    parser.add_argument(
        "--out", type=Path,
        default=PROJECT_ROOT / "processed_data" / "asl_hg_features.npz",
        help="Output .npz path (default: processed_data/asl_hg_features.npz).",
    )
    parser.add_argument(
        "--model", type=Path, default=None,
        help="Path to hand_landmarker.task (default: shared models/ path).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    print(f"[config] data_dir = {args.data_dir}")
    print(f"[config] out      = {args.out}\n")

    processor = DatasetProcessor(data_dir=args.data_dir, model_path=args.model)
    coords, labels, splits = processor.process()
    processor.save(args.out, coords, labels, splits)
    processor.print_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
