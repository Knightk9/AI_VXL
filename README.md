# Project: Owner-Verified Air-Writing Control System (`AI-and-Application`)
- **Active Focus:** `01_air_writing_character_detection` (`ACTIVE_MODE: CV_ENGINEERING`)
- **Security Level:** `YELLOW`
- **Hardware Roadmap (`When/Where`):** Local PC Webcam (Current Dev) -> NVIDIA Jetson Nano 4GB + STM32 Bluepill (Deployment)

## 1. End-to-End System Flow (Anchor 1)
`[Camera RGB (Flipped)]`
-> `SP1: Air-Writing Character Detection ({9, 0, 2, 4} + Reject)` **[ACTIVE]**
-> `SP2: Owner Face Verification (Cosine Similarity Gate)` *[Deferred]*
-> `SP3: Jetson Nano SPI Master -> STM32 Bluepill PWM` *[Deferred]*

## 2. Boundary I/O Signals (Anchor 2 — `Who`)
- **Input:** Mirror-flipped RGB frame `(H, W, 3), uint8`.
- **SP1 Output Envelope:** `{"digit": str | None, "confidence": float, "state": str, "latency_ms": float, "error": str | None}` where `digit in {"9", "0", "2", "4", None}`.

## 3. Security Guardrails (Anchor 3 — `YELLOW`)
- `.env` and `data/test_protected/` are blocked via `.gitignore` and `FORBIDDEN_PATHS`.
- Branch `main` is protected; all commits require manual human review (`Level 2`).

## 4. Sub-Problem Switchboard & `src/` Map (Anchor 4)
- **Locked Problem Tree:** `discovery/problem_tree.md` (`STATUS: LOCKED`)
- **Active Sub-Project:** `01_air_writing_character_detection/`
  - `src/hand_tracker.py`: Dual-hand MediaPipe Hands (`Writing Hand` #8 + `Clutch Hand` fist/open) + EMA filter.
  - `src/stroke_processor.py`: Multi-stroke accumulator (`PEN_DOWN` / `PEN_UP` / `CHAR_COMMIT`) & coordinate/canvas normalizer.
  - `src/digit_classifier.py`: Isolated digit classifier for `{9, 0, 2, 4}` + noise rejection.
  - `src/main.py`: Real-time webcam loop, visual HUD overlay, and FPS/latency logger.