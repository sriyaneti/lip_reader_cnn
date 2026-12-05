"""Crop 96x96 grayscale mouth ROIs (uint8, shape (T,96,96)) with auto_avsr's mediapipe pipeline.

Usage: python src/preprocess.py --split {test,val,train,wildvsr} --n N [--workers 6]
Writes data/crops/<grid_test|grid_val|grid_train|wildvsr>/<id>.npy plus manifest.csv.
"""
import argparse
import csv
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/auto_avsr/preparation/detectors/mediapipe"))
from grid import list_clips, transcript  # noqa: E402

_det = _proc = None


def _init():
    global _det, _proc
    from detector import LandmarksDetector
    from video_process import VideoProcess
    _det, _proc = LandmarksDetector(), VideoProcess(convert_gray=True)


def read_rgb(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else None


def work(job):
    cid, path, text, out = job
    try:
        video = read_rgb(path)
        if video is None:
            return cid, text, None, "unreadable"
        if video.shape[1:3] == (96, 96):
            # WildVSR ships pre-cropped 96x96 mouth ROIs: only convert to gray, do not re-detect
            crops = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in video])
        else:
            crops = _proc(video, _det(video))
        if crops is None:
            return cid, text, None, "no face"
        crops = np.asarray(crops, dtype=np.uint8)
        np.save(Path(out) / f"{cid}.npy", crops)
        return cid, text, len(crops), None
    except Exception as e:
        return cid, text, None, f"{type(e).__name__}: {e}"


def jobs_for(split, n, out):
    jobs = []
    if split == "wildvsr":
        labels = json.load(open(ROOT / "data/WildVSR/labels.json"))
        keys = sorted(labels)
        for k in random.Random(0).sample(keys, min(n, len(keys))):
            jobs.append((Path(k).stem, ROOT / "data/WildVSR/videos" / k, labels[k], out))
        return jobs
    by_spk = {}
    for p in list_clips(ROOT / "data/GRID", split):
        by_spk.setdefault(p.parent.name, []).append(p)
    for spk in sorted(by_spk):
        clips = sorted(by_spk[spk])
        for p in random.Random(0).sample(clips, min(n, len(clips))):
            jobs.append((f"{spk}_{p.stem}", p, transcript(p), out))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test", "wildvsr"])
    ap.add_argument("--n", type=int, required=True, help="clips per speaker (GRID) or total (WildVSR)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or ROOT / "data/crops" / ("wildvsr" if a.split == "wildvsr" else f"grid_{a.split}"))
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(a.split, a.n, str(out))
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers, initializer=_init) as pool:
            results = list(pool.imap(work, jobs))
    else:
        _init()
        results = [work(j) for j in jobs]
    dt = time.time() - t0
    ok = [r for r in results if r[3] is None]
    for cid, _, _, err in results:
        if err:
            print(f"FAIL {cid}: {err}", file=sys.stderr)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcript", "num_frames"])
        w.writerows([(c, t, nf) for c, t, nf, _ in ok])
    print(f"{a.split}: {len(ok)}/{len(jobs)} ok, {dt:.1f}s total, {dt / max(len(jobs), 1):.2f}s/clip -> {out}")


if __name__ == "__main__":
    main()
