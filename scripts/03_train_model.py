#!/usr/bin/env python3
"""
03_train_model.py — ASL Landmark Classifier: Train + Core ML Export
===================================================================

Week 2 deliverable for the ASL -> macOS command translation system.

Pipeline (sequential blocks):
  1. Data Ingestion & Preprocessing
       - Load 63-D normalized hand-landmark vectors + alphanumeric labels from
         processed_data/asl_hg_features.npz.
       - Encode labels -> ints with scikit-learn LabelEncoder; persist the
         label<->int schema to processed_data/label_map.json.
       - Stratified 80/20 train/validation split. If the dataset carries an
         official train/test split (the ASL-HG layout does), the split is done
         WITHIN the 'train' rows and the 'test' rows are kept as a held-out test
         set that is reported but never trained on.
  2. ANE-Optimized PyTorch Architecture
       - A small MLP using only Core ML-friendly ops: Linear, BatchNorm1d,
         ReLU, Dropout. No custom layers -> seamless coremltools conversion.
  3. Execution Framework
       - Adam + CrossEntropyLoss for a parameterized number of epochs.
       - Per-epoch train loss, val loss, val accuracy. Best-val weights saved to
         processed_data/asl_model.pt.
  4. Core ML Conversion
       - Trace the model (+ Softmax) and convert with coremltools, embedding the
         string class labels via ClassifierConfig so the macOS app gets the
         actual character ('A', '7', ...) at inference time.
       - Saved to processed_data/ASLClassifier.mlpackage (ML Program).

Usage:
    python scripts/03_train_model.py
    python scripts/03_train_model.py --epochs 80 --batch-size 256 --lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"

DEFAULT_NPZ = PROCESSED_DIR / "asl_hg_features.npz"
LABEL_MAP_PATH = PROCESSED_DIR / "label_map.json"
TORCH_WEIGHTS_PATH = PROCESSED_DIR / "asl_model.pt"
COREML_PATH = PROCESSED_DIR / "ASLClassifier.mlpackage"

RANDOM_SEED = 42


def _load_landmark_lib():
    """Import the shared feature/augmentation helpers from 01_extract_landmarks.py.

    Guarantees the SAME engineered-feature definition is used for training here
    and for live inference in 04 (single source of truth, no skew).
    """
    src = SCRIPT_DIR / "01_extract_landmarks.py"
    if not src.exists():
        raise FileNotFoundError(f"Cannot find sibling script: {src}")
    spec = importlib.util.spec_from_file_location("extract_landmarks", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ===========================================================================
# Block 1 — Data Ingestion & Preprocessing
# ===========================================================================
class DataModule:
    """Loads the feature archive, encodes labels, and produces splits."""

    def __init__(self, npz_path: Path, val_fraction: float = 0.20) -> None:
        self.npz_path = Path(npz_path)
        self.val_fraction = val_fraction
        self.encoder = None          # sklearn LabelEncoder
        self.class_labels: List[str] = []
        self.lib = _load_landmark_lib()
        self.coord_dim = self.lib.COORD_DIM       # 63
        self.feature_dim = self.lib.FEATURE_DIM   # 77 (model input)
        self.num_landmarks = self.lib.NUM_LANDMARKS

    def load(self):
        """Return (C_train, y_train, C_val, y_val, C_test, y_test).

        C_* are COORDS of shape (n, 21, 3) — NOT final features. Augmentation is
        applied to coords during training, then features are derived via the
        shared 01 featurizer. C_test is empty when no 'test' split is present.
        """
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split

        if not self.npz_path.exists():
            raise FileNotFoundError(
                f"Feature archive not found: {self.npz_path}. "
                "Run scripts/02_process_dataset.py first."
            )

        data = np.load(self.npz_path, allow_pickle=False)
        # v3 stores 'coords'; fall back to legacy 'features' (which were the
        # 63-D normalized coords under the old schema).
        if "coords" in data.files:
            flat = data["coords"].astype(np.float32)
        elif "features" in data.files and data["features"].shape[1] == self.coord_dim:
            flat = data["features"].astype(np.float32)
        else:
            raise ValueError(
                "npz has no 63-D 'coords' array. Re-run 02_process_dataset.py "
                "(schema v3 stores normalized coords for augmentation)."
            )
        C = flat.reshape(-1, self.num_landmarks, 3)
        y_str = data["labels"].astype(str)
        splits = data["splits"].astype(str) if "splits" in data.files else None

        uniq = sorted(set(y_str.tolist()))
        if set(uniq) <= {"train", "test", "all"}:
            raise ValueError(
                f"Labels look like split names {uniq}, not ASL classes. "
                "Re-run 02_process_dataset.py (the leaf-folder label fix)."
            )
        print(f"[data] loaded {C.shape[0]} samples, coords={C.shape[1:]}, "
              f"model_input_dim={self.feature_dim}, {len(uniq)} classes")

        self.encoder = LabelEncoder().fit(y_str)
        self.class_labels = list(self.encoder.classes_)
        y = self.encoder.transform(y_str).astype(np.int64)
        self._save_label_map()

        if splits is not None and "train" in set(splits.tolist()):
            tr_m, te_m = splits == "train", splits == "test"
            C_pool, y_pool = C[tr_m], y[tr_m]
            C_test, y_test = C[te_m], y[te_m]
            print(f"[data] official split: train_pool={C_pool.shape[0]}, "
                  f"held-out test={C_test.shape[0]}")
        else:
            C_pool, y_pool = C, y
            C_test = np.empty((0, self.num_landmarks, 3), np.float32)
            y_test = np.empty((0,), np.int64)
            print("[data] no official split found; 80/20 over all data")

        C_tr, C_val, y_tr, y_val = train_test_split(
            C_pool, y_pool,
            test_size=self.val_fraction,
            stratify=y_pool,
            random_state=RANDOM_SEED,
        )
        print(f"[data] train={C_tr.shape[0]}  val={C_val.shape[0]}  "
              f"test={C_test.shape[0]}")
        return C_tr, y_tr, C_val, y_val, C_test, y_test

    def _save_label_map(self) -> None:
        """Persist the label<->int mapping to JSON."""
        int_to_label = {int(i): str(lbl) for i, lbl in enumerate(self.class_labels)}
        label_to_int = {str(lbl): int(i) for i, lbl in int_to_label.items()}
        payload = {
            "num_classes": len(self.class_labels),
            "feature_dim": self.feature_dim,
            "classes_in_index_order": [str(c) for c in self.class_labels],
            "int_to_label": int_to_label,
            "label_to_int": label_to_int,
        }
        LABEL_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LABEL_MAP_PATH, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"[data] label map -> {LABEL_MAP_PATH}")


# ===========================================================================
# Block 2 — ANE-Optimized PyTorch Architecture
# ===========================================================================
def build_mlp(input_dim: int, num_classes: int, hidden: Tuple[int, ...]):
    """Return an MLP using only Core ML-friendly ops.

    Linear -> BatchNorm1d -> ReLU -> Dropout (x N) -> Linear(logits).
    All ops are natively supported by coremltools and map well onto the ANE.
    """
    import torch.nn as nn

    layers: List[nn.Module] = []
    prev = input_dim
    for h in hidden:
        layers += [
            nn.Linear(prev, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        ]
        prev = h
    layers.append(nn.Linear(prev, num_classes))  # raw logits
    return nn.Sequential(*layers)


# ===========================================================================
# Block 3 — Execution Framework (training loop)
# ===========================================================================
class Trainer:
    def __init__(self, model, device, lr: float, label_smoothing: float = 0.05) -> None:
        import torch.nn as nn
        import torch.optim as optim

        self.torch = __import__("torch")
        self.model = model.to(device)
        self.device = device
        # Label smoothing tempers the over-confident softmax that drives the
        # "confident M" black hole on off-distribution inputs.
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

    def _loader(self, X, y, batch_size: int, shuffle: bool):
        torch = self.torch
        from torch.utils.data import DataLoader, TensorDataset
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def _evaluate(self, loader) -> Tuple[float, float]:
        torch = self.torch
        self.model.eval()
        total, correct, loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                logits = self.model(xb)
                loss_sum += self.criterion(logits, yb).item() * xb.size(0)
                correct += (logits.argmax(1) == yb).sum().item()
                total += xb.size(0)
        return loss_sum / max(total, 1), correct / max(total, 1)

    def fit(self, C_tr, y_tr, X_val, y_val, epochs: int, batch_size: int,
            featurize, augment=None, rng=None):
        """Train with per-epoch augmentation.

        Args:
            C_tr: train COORDS (n,21,3). Augmented + featurized fresh each epoch.
            X_val: pre-featurized validation matrix (n,FEATURE_DIM).
            featurize: fn (n,21,3) -> (n,FEATURE_DIM) float32.
            augment:   fn (n,21,3), rng -> (n,21,3); identity if None.
        """
        torch = self.torch
        val_loader = self._loader(X_val, y_val, batch_size, shuffle=False)

        best_val_acc = -1.0
        best_state = None
        history = []
        for epoch in range(1, epochs + 1):
            # Re-augment in coordinate space, then derive features (single
            # source of truth in 01). New random augmentation every epoch.
            coords_ep = augment(C_tr, rng) if augment is not None else C_tr
            X_tr = featurize(coords_ep).astype("float32")
            train_loader = self._loader(X_tr, y_tr, batch_size, shuffle=True)

            self.model.train()
            run_loss, seen = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()
                run_loss += loss.item() * xb.size(0)
                seen += xb.size(0)
            train_loss = run_loss / max(seen, 1)
            val_loss, val_acc = self._evaluate(val_loader)
            history.append((epoch, train_loss, val_loss, val_acc))
            print(f"[epoch {epoch:3d}/{epochs}] "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"val_acc={val_acc*100:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in self.model.state_dict().items()}

        # Restore best-val weights as the final model.
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return best_val_acc, history


# ===========================================================================
# Block 4 — Core ML Conversion
# ===========================================================================
def export_coreml(model, input_dim: int, class_labels: List[str], out_path: Path,
                  val_acc: float) -> None:
    """Trace (model + Softmax) and convert to a Core ML classifier .mlpackage."""
    import torch
    import torch.nn as nn
    import coremltools as ct

    model.eval().cpu()
    # Append Softmax so the Core ML classifier emits real probabilities; argmax
    # is unchanged, so the predicted class is identical to logit-argmax.
    inference_model = nn.Sequential(model, nn.Softmax(dim=1)).eval()

    example = torch.rand(1, input_dim, dtype=torch.float32)
    traced = torch.jit.trace(inference_model, example)

    classifier_config = ct.ClassifierConfig(class_labels=[str(c) for c in class_labels])
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="landmarks", shape=(1, input_dim),
                              dtype=np.float32)],
        classifier_config=classifier_config,
        convert_to="mlprogram",
        compute_units=ct.ComputeUnit.ALL,          # allow Apple Neural Engine
        minimum_deployment_target=ct.target.macOS13,
    )

    # Embed human-facing metadata so the macOS app needs no side files.
    mlmodel.author = "ASL-OS"
    mlmodel.short_description = (
        f"ASL fingerspelling/alphanumeric classifier from {input_dim}-D features "
        "(63 palm-normalized MediaPipe landmarks + 14 engineered geometric "
        "features). Outputs the predicted character."
    )
    mlmodel.version = "2.0"
    mlmodel.input_description["landmarks"] = (
        f"{input_dim} floats: 63 wrist-normalized (21x3) landmark coords ++ 14 "
        "engineered features (thumb-fingertip distances, fingertip-wrist "
        "distances, finger curl angles). Build with 01's extract_features()."
    )
    # Record provenance in user-defined metadata.
    mlmodel.user_defined_metadata["num_classes"] = str(len(class_labels))
    mlmodel.user_defined_metadata["classes"] = ",".join(str(c) for c in class_labels)
    mlmodel.user_defined_metadata["val_accuracy"] = f"{val_acc:.4f}"

    out_path = Path(out_path)
    if out_path.exists():
        import shutil
        shutil.rmtree(out_path)
    mlmodel.save(str(out_path))
    print(f"[coreml] saved -> {out_path}")

    # Identify the output feature names for the caller / docs.
    spec = mlmodel.get_spec()
    out_names = [o.name for o in spec.description.output]
    print(f"[coreml] outputs: {out_names} (predicted feature: "
          f"{spec.description.predictedFeatureName})")
    return out_names


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--no-augment", action="store_true",
                   help="Disable train-time augmentation (ablation).")
    p.add_argument("--cpu", action="store_true", help="Force CPU (skip MPS).")
    return p.parse_args()


def main() -> int:
    import torch

    args = _parse_args()
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    device = torch.device(
        "mps" if (not args.cpu and torch.backends.mps.is_available()) else "cpu"
    )
    print(f"[config] device={device}  epochs={args.epochs}  "
          f"batch={args.batch_size}  lr={args.lr}  hidden={args.hidden}\n")

    # Block 1 — load COORDS (n,21,3)
    dm = DataModule(args.npz)
    C_tr, y_tr, C_val, y_val, C_test, y_test = dm.load()
    num_classes = len(dm.class_labels)

    # Featurizer / augmenter from the shared 01 library (single source of truth).
    featurize = dm.lib.features_from_coords_batch
    augment = None if args.no_augment else dm.lib.augment_coords_batch
    aug_rng = np.random.default_rng(RANDOM_SEED)
    print(f"[aug] train-time augmentation: "
          f"{'OFF' if args.no_augment else 'in-plane rot ±15° + xy/z jitter'}; "
          f"label_smoothing={args.label_smoothing}\n")

    # Pre-featurize val/test once (no augmentation on eval).
    X_val = featurize(C_val).astype("float32")
    X_test = featurize(C_test).astype("float32") if C_test.shape[0] else \
        np.empty((0, dm.feature_dim), "float32")

    # Block 2
    model = build_mlp(dm.feature_dim, num_classes, tuple(args.hidden))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] MLP {dm.feature_dim} -> {list(args.hidden)} -> {num_classes} "
          f"({n_params:,} params)\n")

    # Block 3
    trainer = Trainer(model, device, args.lr, label_smoothing=args.label_smoothing)
    best_val_acc, _ = trainer.fit(
        C_tr, y_tr, X_val, y_val,
        epochs=args.epochs, batch_size=args.batch_size,
        featurize=featurize, augment=augment, rng=aug_rng,
    )
    print(f"\n[train] best validation accuracy: {best_val_acc*100:.2f}%")

    # Optional held-out test evaluation.
    if X_test.shape[0] > 0:
        test_loader = trainer._loader(X_test, y_test, args.batch_size, shuffle=False)
        test_loss, test_acc = trainer._evaluate(test_loader)
        print(f"[test ] held-out test accuracy:  {test_acc*100:.2f}% "
              f"(loss={test_loss:.4f})")

    # Save PyTorch weights.
    TORCH_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), TORCH_WEIGHTS_PATH)
    print(f"[train] weights -> {TORCH_WEIGHTS_PATH}")

    # Block 4
    export_coreml(model, dm.feature_dim, dm.class_labels, COREML_PATH, best_val_acc)
    print("\n✅ Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
