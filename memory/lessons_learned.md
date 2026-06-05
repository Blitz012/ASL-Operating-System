# Lessons Learned

## Week 3 — Real-time inference robustness ("M black hole" fix)

**Symptom:** the live predictor confidently misclassified many gestures as **M**;
closed-fist letters (M/N/T/S/A/E) overlap and differ mainly in thumb position.

**Diagnosis (do this BEFORE fixing — it's cheap and decisive):**
- Class balance: M=907 vs mean 861 → NOT a prior/imbalance issue.
- Train/infer parity: `02` and `04` both import `normalize()`/`extract_features()`
  from `01` → identical by construction (no train/serve code skew).
- Clean test set: M predicted exactly as often as true (180=180), 99.94% acc.
  → **The black hole is a LIVE distribution-shift problem, not in-distribution.**
  This validated augmentation + engineered features over a "hunt for a bug" path.

**The 4 candidate fixes were deliberated via `/council`. Outcome: it's the wrong
framing to pick one — stack them, and fold the weak/ harmful ones' INTENT in:**
- **#3 Data augmentation** — best risk-adjusted fix (train-only, zero inference
  risk). Implemented in `01.augment_coords_batch`: in-plane rotation ±15° about
  the wrist (this is also #1 "rotational invariance" done robustly, without the
  brittle short-vector canonicalization that fails on closed fists) + xy jitter
  + **larger Z jitter** (this is #4 "Z reality" done right — teach that depth is
  noisy instead of DELETING it; dropping Z would amputate the thumb-tuck signal
  that separates M/N/T). Applied per-epoch in `03`.
- **#2 Feature engineering** — append 14 geometric features to the 63 coords →
  **77-D** input: 4 thumb-tip→fingertip distances, 5 fingertip→wrist distances,
  5 finger curl angles. These hand the small ANE net the exact thumb geometry it
  can't reliably extract from the collapsed point cloud. Defined ONCE in
  `01.extract_features`; `02` (training) and `04` (inference) both use it.
- **#1 standalone rotation** and **#4 Z-pruning**: deliberately NOT done as
  proposed (council judged them weak/net-negative); their intent is folded into
  augmentation as above.
- **Off-menu (judge's reframe, the real UX win):** calibration + gating, since
  none of the 4 fix "*confidently* wrong". Added **label smoothing 0.05** in
  `03`, and in `04`: **temporal smoothing** (mean probs over last 7 frames) +
  an **abstain gate** (top-1 < 0.5 OR top1−top2 margin < 0.15 → show "?" instead
  of guessing). No-hand resets the smoothing buffer.

**Key engineering choices:**
- Augment in COORDINATE space (not raw pixels): rotation about the wrist origin
  commutes with the palm-length uniform scaling, so rotating normalized coords ==
  rotating raw then normalizing; MCP9 stays at radius 1. Engineered
  distances/angles are recomputed from augmented coords (verified rotation-
  invariant in selftest).
- npz schema **v3** now stores `coords` (63-D normalized) so `03` can augment +
  re-featurize each epoch; the 77-D features are derived downstream, never stored.
- Single source of truth in `01`: `COORD_DIM=63`, `ENGINEERED_DIM=14`,
  `FEATURE_DIM=77`. `02`/`03`/`04` import these — no magic numbers.

**Results (after retrain, 60 epochs, augmentation + label smoothing):**
- Validation 99.98%, held-out test **99.94%** (loss 0.38 — the floor is from
  label smoothing, not a regression). ⚠️ As before, clean-dataset accuracy can't
  show the live improvement; the real test is the camera. The augmentation +
  gating are what should reduce the live M collapse.

**Core ML I/O changed:** input `landmarks` is now **[1, 77]** float32
(63 coords ++ 14 engineered). Build it with `01.extract_features()`. Outputs
unchanged: `classLabel` (String) + `classLabel_probs` (dict).

**Run note:** the live camera still cannot be launched from the agent's
background shell (macOS `not authorized to capture video`) — must be run from a
user Terminal/IDE with Camera permission. Model load + inference path verified
headless; only frame capture is gated by TCC.

---

## Week 2 — Model Architecture, Training & Core ML Export

### ⚠️ Data-labeling bug found & fixed (critical)
- The staged ASL-HG dataset is laid out as `data/{train,test}/{0-9,A-Z}/*.jpg`
  (36 classes × 2 splits = 72 leaf folders, ~36k images).
- The original `02_process_dataset.py` used `data/`'s **immediate** subfolders as
  labels, so every vector was mislabeled `"train"`/`"test"` instead of its
  character. The first `asl_hg_features.npz` had `classes == ['test','train']`
  and was useless for training.
- Fix: label by the **leaf folder that directly contains images** (robust to
  both flat `data/<label>/` and nested `data/<split>/<label>/` layouts), and
  store a parallel `splits` array. `03_train_model.py` also has a guard that
  refuses to train if labels look like split names.
- Lesson: the npz did NOT store source paths, so the mislabel could only be
  fixed by **re-extracting** (re-running MediaPipe over all 36k images). Storing
  a `source`/`path` column would have made relabeling free — reconsider for any
  future schema bump.

### Re-extraction results
- 36,000 images seen → **30,989 vectors** extracted (**86.1%**; 5,011 images had
  no confidently-detected hand, 0 decode errors).
- Splits in npz: `train=24,812`, `test=6,177`. Per-class counts 302–1000.
- npz keys: `features (30989,63) float32`, `labels`, `classes (36)`, `splits`,
  `feature_dim=63`, `schema_version=asl-hg/onehand-63d/v2`, `max_num_hands_detected=2`.

### Model & training (`03_train_model.py`)
- **Architecture (ANE-friendly):** MLP `63 → [256, 128] → 36`, blocks of
  `Linear → BatchNorm1d → ReLU → Dropout(0.3)`, final `Linear` logits.
  **54,692 params.** Only Core ML-supported ops (no custom layers).
- **Training:** Adam (lr 1e-3), CrossEntropyLoss, 60 epochs, batch 256, device
  **MPS**. Stratified **80/20** split on the official `train` pool
  (train=19,849 / val=4,963); official `test` (6,177) held out for reporting.
  Best-val weights saved (not last-epoch).
- **Final metrics:** validation accuracy **100.00%**, held-out **test accuracy
  99.97%** (test loss 0.0053).
- ⚠️ **Caveat on the near-perfect score:** 63-D wrist-normalized landmarks make
  fingerspelling on this clean/curated dataset trivially separable, and the
  train/test images likely share a very similar distribution (possibly rendered
  or same-capture-rig). Expect **lower accuracy on live FaceTime-camera input**
  (lighting, motion blur, partial hands, the 14% no-hand rate). Treat 99.97% as
  an upper bound, not a field estimate. Letters J and Z are *motion* signs in
  real ASL — a single-frame model cannot truly distinguish those dynamics.

### Artifacts produced (in `processed_data/`)
- `asl_model.pt` — PyTorch `state_dict` (227 KB).
- `label_map.json` — `int_to_label` / `label_to_int` / `classes_in_index_order`
  (LabelEncoder order: `0..9` then `A..Z`), plus `num_classes=36`, `feature_dim=63`.
- `ASLClassifier.mlpackage` — Core ML **ML Program** (124 KB).

### Core ML model I/O contract (for the macOS app)
- **Input:** `landmarks`, MultiArray **shape `[1, 63]`**, float32 — the SAME
  wrist-normalized 63-D vector produced by `LandmarkNormalizer` (slot-0 hand).
- **Outputs:** `classLabel` (**String** — the predicted character, e.g. `'A'`)
  and `classLabel_probs` (**Dictionary** String→Double, sums to 1.0).
  `predictedFeatureName = classLabel`.
- Built via `torch.jit.trace(Sequential(model, Softmax))` →
  `ct.convert(..., classifier_config=ct.ClassifierConfig(class_labels=...),
  convert_to="mlprogram", compute_units=ALL, minimum_deployment_target=macOS13)`.
  String labels are embedded, so the app gets the character directly (no side
  files needed at inference). Class list also mirrored into user-defined metadata.

### Dependency caveats (Week 2)
- `torch 2.8.0` — coremltools 9.0 warns it's "not tested" (max tested 2.7.0);
  conversion worked fine regardless.
- `coremltools 9.0` warns `scikit-learn 1.6.1` is unsupported for ITS sklearn
  converter — irrelevant here (we only use sklearn's LabelEncoder/split, not
  coremltools' sklearn conversion).
- coremltools renames an internal output (`'38' → 'var_38'`) — harmless; the
  classifier outputs are still `classLabel` / `classLabel_probs`.
- Conversion must run from a **CPU**-placed, `eval()` model; trace with a
  `torch.rand(1,63)` example input.

---

## Week 1 — Environment Verification & Feature Extraction

### Environment (verified 2026-06-04)
- **Platform:** Apple Silicon (M1 Max). MediaPipe runs on the Metal GL backend
  (`GL version: 2.1 Metal`) and creates a TensorFlow Lite **XNNPACK** CPU
  delegate. Inference is CPU/GPU via TFLite here — not yet the Apple Neural
  Engine. ANE acceleration will require Core ML conversion later (Week 2+).
- **Python:** the venv is **Python 3.9** (`venv/bin/python`). There is no global
  `python` on PATH — always invoke `./venv/bin/python`.
- **Installed versions:** opencv-python `4.13.0`, mediapipe `0.10.35`,
  numpy `2.0.2`.

### ⚠️ Critical dependency discovery: MediaPipe has NO legacy `solutions` API
- The installed `mediapipe 0.10.35` is a **stripped / Tasks-only build**. Its
  top-level package contains only `tasks/` and `modules/`, and `__init__.py`
  exposes just `Image` and `ImageFormat`.
- `mediapipe.solutions.hands` **does not exist** (`AttributeError`), and neither
  does `mediapipe.python`. Any tutorial using `mp.solutions.hands.Hands(...)`
  or `mp.solutions.drawing_utils` will **fail** in this environment.
- **Resolution:** use the modern **Tasks API**:
  `from mediapipe.tasks.python import vision` → `vision.HandLandmarker`,
  `vision.HandLandmarkerOptions`, `vision.RunningMode`, plus
  `BaseOptions` from `mediapipe.tasks.python.core.base_options`.
- The Tasks API needs an on-disk model bundle. Downloaded to
  `models/hand_landmarker.task` (~7.8 MB):
  ```
  curl -sSL -o models/hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
  ```
- **Running modes differ per script:** live camera uses `RunningMode.VIDEO`
  with `detect_for_video(image, timestamp_ms)` (timestamp must be strictly
  increasing — we use `frame_idx * 33`). Bulk images use `RunningMode.IMAGE`
  with `detect(image)`.
- **No bundled drawing utilities** in this build. The 21-point skeleton is drawn
  manually with OpenCV using a hardcoded `HAND_CONNECTIONS` edge list (see
  `01_extract_landmarks.py`).

### Landmark data structures (Tasks API vs legacy)
- Tasks API result: `result.hand_landmarks` is a **plain Python list** of hands;
  each hand is a **list of 21 landmark objects** with `.x/.y/.z` (normalized to
  [0,1] for x/y; z is relative depth). This differs from the legacy
  `NormalizedLandmarkList` (which had a `.landmark` attribute).
- `LandmarkNormalizer.to_array()` was written to accept **all three** forms:
  legacy `.landmark` wrapper, Tasks list-of-objects, and a raw `(21,3)` array —
  so the same normalizer serves live + bulk + unit tests.

### Cross-script import (numeric filename gotcha)
- Filenames `01_extract_landmarks.py` / `02_process_dataset.py` start with a
  digit → **not importable** with a normal `import` statement.
- Script 2 loads the shared `LandmarkNormalizer` from Script 1 via
  `importlib.util.spec_from_file_location(...)`. This guarantees identical
  normalization math across training data and live inference.
- Script 1's camera loop is guarded behind `if __name__ == "__main__":`, so the
  importlib load is **side-effect free** (no camera/GUI initialization).
- Script 1 also exports `FEATURE_DIM` and `DEFAULT_MODEL_PATH`, which Script 2
  reuses to avoid duplicated constants.

### Normalization math (translation + UNIFORM scale invariance)
- Vector is **63-D** (21 landmarks × x,y,z).
- Step 1 — translate: subtract wrist (landmark 0) → wrist at origin (removes
  position in frame).
- Step 2 — **uniform** scale: divide ALL x/y/z by a SINGLE scalar = the
  wrist→middle-finger-MCP (landmark 0→9) Euclidean distance, i.e. the **palm
  length**. Isotropic → aspect ratio preserved; MCP9 lands at radius 1.0,
  fingertips extend beyond for tall gestures.
- Verified by `--selftest`: translation+uniform-scale invariance, MCP9 radius
  == 1.0, and an explicit aspect-ratio-preservation check.

> **Week-3 fix (normalization v2).** The original Step 2 divided by the **max**
> landmark-to-wrist distance. That is still uniform scaling (NOT per-axis
> Min-Max — a common misdiagnosis), but it couples the scale to whichever finger
> is most extended: a tall 'W' (fingertip = farthest point) and a compact 'O'
> both get their farthest point forced to radius 1.0, collapsing their scale
> difference → confident W→O misclassification. Switching the scalar to the
> pose-stable palm length keeps tall vs compact distinct (demo: normalized
> middle-fingertip y = 3.0 tall vs 1.2 compact). The math lives only in
> `01_extract_landmarks.py`; `02` and `04` import it, so the change is global.
> Requires re-extracting the npz and retraining (features changed).

### ⚠️ Dataset NOT staged yet
- `data/` is **empty** except for an empty nested `data/data/` folder. The
  ASL-HG dataset is **not actually present**, so Script 2 currently extracts 0
  vectors (it warns and writes an empty archive — handled gracefully).
- Expected layout for Script 2: `data/<LABEL>/*.{jpg,png,...}` where each
  immediate subfolder name is the alphanumeric class label. Image search is
  recursive per label folder.
- **Action item:** stage the real ASL-HG images under `data/<label>/` then run
  `./venv/bin/python scripts/02_process_dataset.py`.

### Verification performed
- `01 --selftest`: normalization shape, invariance, Tasks-object path, unit
  radius — all PASS.
- `HandLandmarker` smoke test: model loads, `detect()` runs on a blank frame.
- Script 2 error handling validated on a synthetic dataset: blank/noise images →
  `no_hand`; non-image bytes → `decode_error`; counters & summary correct.
- Positive path validated end-to-end: mock landmarks → `normalize` → `vstack` →
  `np.savez_compressed` → reload → correct shapes/labels/classes, all values
  finite and in [-1, 1].
- **Not auto-verified:** the live camera feed (requires an interactive GUI
  window + macOS Camera permission for the terminal). Run manually:
  `./venv/bin/python scripts/01_extract_landmarks.py`.

### macOS notes
- First run must grant **Camera** permission to the terminal/IDE under
  System Settings → Privacy & Security → Camera, or `VideoCapture(0)` opens but
  returns empty frames.
- `.gitignore` updated to also exclude `*.task` / `models/` (downloadable model
  bundles), `__pycache__/`, and `processed_data/` (regenerable derived data).

---

## Design decision — one hand vs. both hands (council deliberation)

**Decision: detect up to 2 hands at the DETECTOR (`num_hands=2`), but keep the
trained feature vector / model ONE-handed (63-D) for now.** Confidence ~85%.

### Why (the key insight)
- The decision is NOT really a runtime flag — it is about the **data contract**.
  The detector cap is near-free (MediaPipe's palm detector scans the whole frame
  regardless; `num_hands` only bounds extra landmark-regression passes ≈ a few
  ms on ANE/Metal). The expensive, hard-to-reverse thing is the `.npz` schema,
  the wrist-normalization, and the classifier input width.
- ~40–60% of the natural ASL lexicon is two-handed (Battison 1978; ASL-LEX), and
  many command-grade signs (HELP, STOP, FINISH/DONE, MORE, OPEN/CLOSE) are
  two-handed — so the system will eventually need both hands.
- BUT the current ASL-HG dataset is one-handed fingerspelling/alphabet. A 126-D
  two-handed model trained on it would have ~half its vector as constant padding
  and could not learn two-handed structure anyway → premature.

### Gotchas surfaced by the council (now handled in code)
- **Padding collision:** after wrist-normalization, landmark 0 == `(0,0,0)`, so
  zero-padding an "absent" hand is numerically identical to a present wrist.
  Never zero-pad to mean absent — use a present/absent flag (or NaN) IF/when a
  two-handed schema is built.
- **Hand ordering / handedness:** MediaPipe returns hands in arbitrary order and
  its handedness label is a soft prediction that flips under mirroring/occlusion.
  → We added `canonical_hand_order()` in `01_extract_landmarks.py`: sort hands by
  **wrist x-coordinate** (deterministic, mirror-robust). Both scripts use it;
  the dataset script selects slot-0 (left-most) as the primary hand instead of
  arbitrary index 0.
- **Front-camera mirroring (important):** the live script previously flipped the
  frame *before* detection, inverting handedness/ordering vs. the un-mirrored
  dataset images. Fixed: **detect on the un-mirrored frame, mirror only the
  display** (overlay x is flipped via `mirror_x` in `_draw_skeleton`).
- **Don't store the 2nd hand for the static dataset:** the ASL-HG source images
  persist on disk, so re-extraction is free and lossless. The real insurance
  against irreversible loss is retaining **source media**, not eagerly persisting
  an always-empty second hand. (For a future *live recording* mode, per-frame raw
  landmarks/frames WOULD need to be stored — single stills can't reconstruct
  motion.)
- **Dynamic/temporal signs deferred:** a single 63-D frame is a static primitive;
  motion-based commands are a Phase-2 concern, explicitly out of Week-1 scope.

### Code changes made
- `01_extract_landmarks.py`: `DEFAULT_NUM_HANDS = 2`; `canonical_hand_order()`
  helper; live loop detects on un-mirrored frame and renders/logs **all** detected
  hands in canonical slot order with their handedness label; mirror-aware overlay.
- `02_process_dataset.py`: detector runs at `num_hands=2`; primary hand chosen by
  canonical wrist-x order; `.npz` now carries `schema_version`
  (`asl-hg/onehand-63d/v2`) and `max_num_hands_detected`, with an assertion that
  feature width == `FEATURE_DIM` (63, the single source of truth).

### When to revisit (switch to a true two-handed model)
Trigger any of: (a) a target command is genuinely two-handed; (b) a balanced
two-handed dataset exists. Then move to 126-D with an explicit present/absent
flag (not zero-pad), wrist-x canonical ordering (validated for crossed hands),
and consider inter-hand relative features + a temporal model.

### Council process note
The `/council` skill assumes an Agent-Team framework (`TeamCreate` + peer-to-peer
`SendMessage` + `TeamDelete`) that is **not available** in this environment, and
`codex`/`dev-scan` are absent. Ran an adapted "Standard" council: 3 parallel
panelist subagents → step-back judge → one targeted re-debate → synthesis.
