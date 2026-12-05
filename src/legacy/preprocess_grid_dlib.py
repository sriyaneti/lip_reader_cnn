"""Crop GRID clips to Auto-AVSR-style mouth ROIs and cache them as .npy.

Reproduces third_party/auto_avsr/preparation (AVSRDataLoader, "retinaface"
path): per-frame face detection -> 68 iBUG landmarks, interpolation of missed
frames, temporal smoothing (window 12), similarity transform onto the 20words
mean face using stable points (28,33,36,39,42,45,48,54), grayscale, 96x96 crop
centred on the mouth landmarks 48-67. The VideoProcess class is imported
unchanged from third_party/auto_avsr/preparation/detectors/retinaface.

Detector: Auto-AVSR's own detectors cannot run here (mediapipe >= 0.10.30, the
only builds for Python 3.13, dropped the legacy mp.solutions API; the ibug
RetinaFace+FAN stack needs weights fetched from GitHub LFS). Instead we use
dlib's HOG face detector + its 68-point shape predictor (models shipped by the
PyPI package face_recognition_models). The 68 points follow the same iBUG
convention as FAN, so the alignment / crop code is identical. CPU only. The training-time VideoTransform (/255, crop 88, normalize) is NOT
applied here; it runs on the cached uint8 crops in the dataloader.

Output: data/processed/GRID/{split}/{speaker}/{clip}.npy  (uint8, T x 96 x 96)
        data/processed/GRID/{split}.csv  (path, n_frames, transcript)
        data/processed/GRID/{split}_failed.csv  (path, error)

Usage (from the project root):
    .venv/Scripts/python src/preprocess_grid.py --splits train val test
    .venv/Scripts/python src/preprocess_grid.py --splits train --limit 5 --debug-png scratch/
Already-processed clips are skipped, so the script can be re-run to resume.
"""
import argparse
import csv
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import list_clips, split_of, transcript  # noqa: E402

# Auto-AVSR's preparation dir (appended, not prepended, so its utils.py /
# transforms.py never shadow anything else).
sys.path.append(str(ROOT / "third_party" / "auto_avsr" / "preparation"))

_detector = None
_video_process = None


def _init_worker():
    global _detector, _video_process
    cv2.setNumThreads(1)
    from detectors.retinaface.video_process import VideoProcess
    _detector = DlibLandmarksDetector()
    _video_process = VideoProcess(convert_gray=True)


class DlibLandmarksDetector:
    """Drop-in for Auto-AVSR's retinaface LandmarksDetector: list of (68,2) arrays or None."""

    def __init__(self):
        import dlib
        import face_recognition_models
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(face_recognition_models.pose_predictor_model_location())
        self._dlib = dlib

    def detect(self, video_frames, upsample):
        landmarks = []
        for frame in video_frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            faces = self.detector(gray, upsample)
            if len(faces) == 0:
                landmarks.append(None)
                continue
            # largest face, same criterion as Auto-AVSR (w + h)
            box = max(faces, key=lambda r: r.width() + r.height())
            shape = self.predictor(gray, box)
            landmarks.append(np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float64))
        return landmarks

    def __call__(self, video_frames):
        landmarks = self.detect(video_frames, 0)
        if all(lm is None for lm in landmarks):  # retry with upsampling for small faces
            landmarks = self.detect(video_frames, 1)
        assert any(lm is not None for lm in landmarks), "no face detected in any frame"
        return landmarks


def load_video_rgb(path):
    """Decode all frames as RGB uint8 (T, H, W, 3), same as torchvision.io.read_video."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise IOError("could not decode any frames")
    return np.stack(frames)


def process_clip(job):
    """job = (src, dst). Returns (src, dst, n_frames or None, error or None)."""
    src, dst = job
    try:
        video = load_video_rgb(src)
        landmarks = _detector(video)  # raises AssertionError if no face in any frame
        crops = _video_process(video, landmarks)
        if crops is None:
            raise ValueError("no landmarks")
        crops = np.asarray(crops, dtype=np.uint8)
        if crops.ndim != 3 or crops.shape[1:] != (96, 96):
            raise ValueError(f"bad crop shape {crops.shape}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npy"
        np.save(tmp, crops)
        os.replace(tmp, dst)
        return src, dst, len(crops), None
    except Exception as e:  # log and skip
        msg = f"{type(e).__name__}: {e}".strip()
        if not str(e):
            msg += " " + traceback.format_exc(limit=1).strip().splitlines()[-1]
        return src, dst, None, msg


def select_clips(root, split, n_train, seed):
    clips = list_clips(root, split=split)
    if split != "train" or n_train is None or n_train >= len(clips):
        return clips
    by_spk = defaultdict(list)
    for c in clips:
        by_spk[c.parent.name].append(c)
    spks = sorted(by_spk, key=lambda s: int(s[1:]))
    rng = random.Random(seed)
    base, extra = divmod(n_train, len(spks))
    extra_spks = set(rng.sample(spks, extra))
    chosen = []
    for s in spks:
        k = base + (s in extra_spks)
        chosen += rng.sample(by_spk[s], min(k, len(by_spk[s])))
    return sorted(chosen)


def dst_for(out, split, src):
    return str(Path(out) / split / src.parent.name / (src.stem + ".npy"))


def rel(p):
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


_progress = {}


def write_progress(out, split, done, total, failed):
    _progress[split] = f"{split}: {done}/{total} clips done, {failed} failed  ({time.strftime('%H:%M:%S')})"
    write_progress_raw(out)


def write_progress_raw(out):
    os.makedirs(out, exist_ok=True)
    lines = [_progress[k] for k in ("train", "val", "test") if k in _progress]
    with open(Path(out) / "progress.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


def run_split(args, split):
    clips = select_clips(args.root, split, args.n_train, args.seed)
    if args.limit:
        clips = clips[: args.limit]
    jobs = [(str(c), dst_for(args.out, split, c)) for c in clips]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"[{split}] {len(jobs)} clips selected, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to process with {args.workers} workers", flush=True)

    failed = []
    t0 = time.time()
    done = 0
    if todo:
        if args.workers > 1:
            pool = Pool(args.workers, initializer=_init_worker)
            it = pool.imap_unordered(process_clip, todo, chunksize=2)
        else:
            _init_worker()
            pool, it = None, map(process_clip, todo)
        for src, dst, n, err in it:
            done += 1
            if err:
                failed.append((rel(src), err))
                print(f"[{split}] FAILED {rel(src)}: {err}", flush=True)
            if done % 100 == 0 or done == len(todo):
                write_progress(args.out, split, len(jobs) - len(todo) + done, len(jobs), len(failed))
            if done % 50 == 0 or done == len(todo):
                dt = time.time() - t0
                print(f"[{split}] {done}/{len(todo)}  {done / dt:.2f} clips/s  "
                      f"elapsed {dt / 60:.1f} min  eta {(len(todo) - done) / (done / dt) / 60:.1f} min  "
                      f"failed {len(failed)}", flush=True)
        if pool:
            pool.close()
            pool.join()
    dt = time.time() - t0

    # Manifest: every selected clip whose crop exists (includes earlier runs).
    rows = []
    for src, dst in jobs:
        if os.path.exists(dst):
            n = np.load(dst, mmap_mode="r").shape[0]
            rows.append((rel(dst), n, transcript(src)))
    os.makedirs(args.out, exist_ok=True)
    man = Path(args.out) / f"{split}.csv"
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "n_frames", "transcript"])
        w.writerows(rows)
    if failed:
        with open(Path(args.out) / f"{split}_failed.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "error"])
            w.writerows(failed)
    write_progress(args.out, split, len(rows), len(jobs), len(failed))
    _progress[split] += "  [split finished, manifest written]"
    write_progress_raw(args.out)
    print(f"[{split}] done: {len(rows)}/{len(jobs)} in manifest {rel(man)}, "
          f"{len(failed)} failed this run, {len(todo)} processed in {dt / 60:.1f} min "
          f"({len(todo) / max(dt, 1e-9):.2f} clips/s)", flush=True)
    return jobs


def save_debug_pngs(jobs, outdir, n=3):
    os.makedirs(outdir, exist_ok=True)
    k = 0
    for src, dst in jobs:
        if not os.path.exists(dst):
            continue
        crops = np.load(dst)
        idx = np.linspace(0, len(crops) - 1, 6).astype(int)
        strip = np.concatenate([crops[i] for i in idx], axis=1)
        name = f"{Path(dst).parent.name}_{Path(dst).stem}.png"
        cv2.imwrite(os.path.join(outdir, name), cv2.resize(strip, None, fx=2, fy=2))
        # also the full first frame for context
        frame = load_video_rgb(src)[0]
        cv2.imwrite(os.path.join(outdir, name.replace(".png", "_frame0.png")),
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        k += 1
        if k >= n:
            break
    print(f"wrote {k} debug strips to {outdir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "data" / "GRID"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "GRID"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    choices=["train", "val", "test"])
    ap.add_argument("--n-train", type=int, default=3000,
                    help="training clips, sampled evenly over speakers (default 3000; 0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    ap.add_argument("--limit", type=int, default=0, help="only the first N selected clips per split (testing)")
    ap.add_argument("--debug-png", default=None, help="write a few crop strips as PNGs here")
    args = ap.parse_args()
    if args.n_train == 0:
        args.n_train = None

    for split in args.splits:
        jobs = run_split(args, split)
        if args.debug_png:
            save_debug_pngs(jobs, args.debug_png)


if __name__ == "__main__":
    main()
