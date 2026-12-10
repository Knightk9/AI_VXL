# Module Specification: Air-Writing Character Detection (`{9, 0, 2, 4}` + Reject)
- **STATUS:** DRAFT *(Review and change to `APPROVED` before coding `src/`)*
- **VERSION:** V1 — Keyboard-Controlled Canvas Demo (`Q / W / E / R`, PNG-only) *(Dual-Hand Clutch deferred to V2)*
- **UPDATED_DATE:** 2026-11-28
- **TARGET_DEADLINE:** 2026-12-06

## 1. Goal
- Detect and classify **1 isolated air-written digit per commit** from `{"0", "2", "4", "9"}` in real time using a single RGB webcam, while reliably **rejecting noise and non-target drawings** (`digit = None`).
- Follow the clean canvas-based workflow of `Air_Draw_Classifier` (no trajectory/CSV storage in V1): draw fingertip lines directly onto a black 2D virtual canvas (stripping camera background), filter noise via a dedicated 2D `preprocessor`, save/preview as **lossless `28x28` PNG**, and classify with a lightweight **PyTorch CNN** (`< 5 MB`) upgraded to 5 classes (`{0, 2, 4, 9, REJECT}`).

## 2. Controls & Interaction Flow (Demo V1)
- **`W` / `w` (Toggle Pen):** Switches between `PEN_DOWN` (drawing white strokes on black virtual canvas) and `PEN_UP` (hover/pause without clearing canvas — supports multi-stroke digits like `"4"`).
- **`E` / `e` (Clear):** Clears the virtual canvas and resets timer/state.
- **`R` / `r` (Submit / Commit):** Triggers `CHAR_COMMIT` → runs `preprocessor` + `digit_classifier` on the current canvas, displays prediction + confidence + `28x28` preview on HUD, and optionally saves the lossless `28x28` **PNG** image.
- **`Q` / `q` (Quit):** Releases webcam and exits cleanly.
- *Extensibility:* Control input is abstracted behind a trigger interface so V2 can swap in `DualHandClutchTrigger` without changing canvas, preprocessing, or classifier logic.

## 3. Architecture & Module Responsibilities (`01_air_writing_character_detection/src/`)
1. **`hand_tracker.py` (Capture & Denoise Source):**
   - Enforces `cv2.flip(frame_bgr, 1)` + `BGR -> RGB` conversion **before** MediaPipe Hands (`max_num_hands=1` in V1, `model_complexity=0`) so `{9, 0, 2, 4}` are never horizontally mirrored.
   - Extracts index fingertip (`landmark #8`) and applies EMA smoothing to suppress hand tremor.
2. **`virtual_canvas.py` (2D Black Canvas & Pen State):**
   - Maintains a single-channel black canvas (`np.ndarray`, shape `(H, W)`, `uint8`, `0` = background, `255` = ink) and pen state (`PEN_UP`, `PEN_DOWN`, `CHAR_COMMIT`).
   - Draws continuous anti-aliased lines from `prev_point` to current fingertip when `PEN_DOWN`; resets `prev_point = None` on `PEN_UP`, hand loss, or sudden jump (`> MAX_JUMP_RATIO`, preventing diagonal tracking-drop artifacts).
   - Enforces optional safety ceiling `MAX_CHAR_DURATION_SEC = 10.0` from first drawn pixel on the current canvas.
   - Provides helper to save processed `28x28` image as lossless `.png`.
3. **`preprocessor.py` (Dedicated 2D Noise-Rejection Rules & MNIST Normalizer):**
   - Upgraded directly from `Air_Draw_Classifier/preprocessing/utils.py`:
   - **2D Noise Cleaning:** Uses connected-component filtering (`cv2.connectedComponentsWithStats`) to remove tiny stray noise speckles/dots before cropping.
   - **Pre-CNN Geometric Rejection Gate (returns `None` immediately if violated):**
     - Blank canvas or ink pixel count `< MIN_INK_PIXELS`.
     - Bounding box area `< MIN_BBOX_AREA`.
     - Extreme aspect ratio (`> 6.0` or `< 1/6.0`, e.g., thin straight line).
     - Too many disconnected fragments (`num_components > MAX_COMPONENTS`, default `4`).
     - Excessive ink density (`ink_density > MAX_INK_DENSITY`, chaotic scribbles) or draw duration `> MAX_CHAR_DURATION_SEC` (`10.0s`).
   - **MNIST `28x28` Normalization:**
     - Crops bounding box, scales longest side to `20px` preserving aspect ratio (clamping `new_w, new_h >= 1` to fix the zero-size resize crash in `Air_Draw_Classifier`), centers by **Center-of-Mass** onto a black `28x28` canvas, applies light Gaussian blur, and returns:
       - `tensor`: `torch.Tensor` (`float32`, shape `(1, 1, 28, 28)`, normalized to `[-1, 1]`).
       - `png_img`: `np.ndarray` (`uint8`, shape `(28, 28)`, `[0, 255]`) for HUD preview & lossless PNG saving.
4. **`digit_classifier.py` (Lightweight PyTorch Open-Set CNN):**
   - Upgraded `Air_Draw_Classifier` (`MNISTNet`) PyTorch CNN with `BatchNorm2d`, `Dropout`, and **5 output classes**: `{0: "0", 1: "2", 2: "4", 3: "9", 4: "REJECT"}` (`< 5 MB`).
   - **Robust Training (`scripts/train_classifier.py`):**
     - Positive `{0, 2, 4, 9}`: MNIST + hard air-writing augmentations (rotation `±20°`, shear, scale, elastic distortion, erode/dilate thickness variation, random micro-cutout for tracking drops, stray edge dots).
     - `REJECT` class: MNIST non-target digits `{1, 3, 5, 6, 7, 8}` + synthetic noise drawings (lines, zigzags, spirals, scribbles, partial/cut digits).
     - Supports iterative **hard-negative fine-tuning** directly from saved `28x28` lossless **PNG** folders collected during live webcam runs.
   - **Post-CNN Dual Gate:** Emits `digit` ONLY if `pred != "REJECT"`, `confidence >= CONF_THRESHOLD` (default `0.85`), AND `(top1_prob - top2_prob) >= MARGIN_THRESHOLD` (default `0.25`); otherwise emits `digit = None`.
5. **`main.py` (Live OpenCV App & HUD):**
   - Pure OpenCV webcam loop (`Q / W / E / R`) with mirrored feed, drawn canvas overlay, prominent `PEN_DOWN` / `PEN_UP` status badge, live `28x28` CNN input preview box, prediction/rejection banner, and FPS/latency counter.

## 4. Inputs & Outputs
- **Input:** `frame_bgr` (`np.ndarray`, shape `(H, W, 3)`, `uint8`) + keyboard event (`key: int`).
- **Output Envelope (per frame, aligned with `README.md` Anchor 2):**
  ```python
  {
      "digit": str | None,              # "0", "2", "4", "9", or None (rejected / not committed)
      "confidence": float,              # 0.0 - 1.0
      "pen_state": Literal["PEN_UP", "PEN_DOWN", "CHAR_COMMIT"],
      "latency_ms": float,
      "error": str | None,
  }
  ```
- `digit` is emitted ONLY upon `CHAR_COMMIT` (`R`) when both Pre-CNN rules and Post-CNN dual gates pass; otherwise `None`.

## 5. Edge Cases & Security (`YELLOW`)
- **Multi-stroke `"4"`:** Toggle `W` to `PEN_UP` resets `prev_point` without wiping the canvas; toggle `W` back to `PEN_DOWN` draws stroke #2; press `R` to classify the combined 2-stroke canvas.
- **Zero-dimension resize bug:** Thin lines are rejected by `MAX_ASPECT_RATIO` and safely clamped with `max(1, ...)` during `20x20` resizing.
- **Tracking loss / sudden jump:** Gaps `> MAX_JUMP_RATIO` reset `prev_point` instead of connecting a straight noise line across the canvas.
- **Missing / corrupted frames or 0 hands detected:** Return graceful envelope with `pen_state="PEN_UP"` and `error` message if frame is invalid; never crash.
- **Security:** Never touch `data/test_protected/` or `.env`; no hardcoded absolute paths or secrets; no `eval()`, `exec()`, or `shell=True`; saved samples use lossless `.png` in a configurable non-protected directory.

## 6. Performance & Technical Constraints
- Target steady-state runtime: `>= 25 FPS` (`< 40 ms/frame`) on Local PC CPU (pure OpenCV + MediaPipe Lite + PyTorch CPU inference).
- Model artifact size: `< 5 MB` (Jetson Nano 4GB ARM64 compatible).
- Strict PEP-8 (`black`, `flake8`), mandatory type hints on public functions, explicit array/tensor shape & color-order comments.

## 7. Acceptance Criteria (MUST Be Measurable)
- [ ] `pytest tests/test_air_writing.py -v` passes 100%:
  - [ ] Synthetic 2-stroke `"4"` drawn onto `VirtualCanvas` across a `PEN_UP` pause preprocesses and classifies as `"4"` on `CHAR_COMMIT` (`R`).
  - [ ] Blank canvas, tiny jitter dots (`< MIN_INK_PIXELS`), thin line (aspect ratio > 6:1), excessive fragments (`> 4`), and duration `> 10s` are rejected (`digit is None`) without crashing.
  - [ ] Empty/corrupted frame and 0-hand frame return valid envelope without raising exceptions.
  - [ ] `preprocessor` returns `float32` tensor `(1, 1, 28, 28)` in `[-1, 1]` and `uint8` `(28, 28)` image savable as lossless PNG.
- [ ] Classifier validation metrics (held-out MNIST + noisy/non-digit test split):
  - [ ] Accuracy on noisy `{0, 2, 4, 9}` >= `95%`.
  - [ ] False Acceptance Rate (FAR) on `{1, 3, 5, 6, 7, 8}` + synthetic noise <= `5%`.
  - [ ] Model checkpoint size `< 5 MB`.
- [ ] Live webcam demo (`python 01_air_writing_character_detection/src/main.py`) achieves `>= 25 FPS`, cleanly operates with `Q / W / E / R`, displays `28x28` preview, and recognizes `{0, 2, 4, 9}` without mirrored inversion.
