# Legacy scripts (not used for any reported result)

Kept for reference only. They were written before the shared `src/preprocess.py` and `src/evaluate.py` existed and are not maintained. They expect to sit in `src/`, so move them back there before running.

- `preprocess_grid_dlib.py`: an earlier GRID mouth-crop script that uses a dlib face detector with Auto-AVSR's retinaface crop code. Its crops do not match `src/preprocess.py` (mediapipe), so none were used for training or evaluation.
- `evaluate_manifest.py`: an earlier single-condition evaluator. `src/evaluate.py` replaced it.
