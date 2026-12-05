"""Visual corruptions for GRID-C / WildVSR-C. Operate on uint8 frames (T, H, W[, C]).

Usage: python src/corrupt.py in.mpg out_dir   -> writes one .mp4 per corruption/severity
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SEVERITIES = {
    "blur": [3, 7],          # gaussian kernel size
    "lowres": [4, 8],        # downsample factor
    "occlusion": [0.15, 0.3],  # fraction of frame covered by a box
    "framedrop": [0.2, 0.4],   # fraction of frames dropped (repeat previous)
    "jpeg": [20, 8],         # JPEG quality
}


def blur(f, k):
    return np.stack([cv2.GaussianBlur(x, (k, k), 0) for x in f])


def lowres(f, s):
    h, w = f.shape[1:3]
    return np.stack([cv2.resize(cv2.resize(x, (w // s, h // s), interpolation=cv2.INTER_AREA),
                                (w, h), interpolation=cv2.INTER_LINEAR) for x in f])


def occlusion(f, frac, rng=None):
    rng = rng or np.random.default_rng(0)
    f = f.copy(); h, w = f.shape[1:3]
    bh, bw = int(h * np.sqrt(frac)), int(w * np.sqrt(frac))
    y, x = rng.integers(0, h - bh), rng.integers(0, w - bw)
    f[:, y:y + bh, x:x + bw] = 0
    return f


def framedrop(f, p, rng=None):
    rng = rng or np.random.default_rng(0)
    f = f.copy()
    for t in range(1, len(f)):
        if rng.random() < p:
            f[t] = f[t - 1]
    return f


def jpeg(f, q):
    out = []
    for x in f:
        _, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
        out.append(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED))
    return np.stack(out)


FUNCS = {"blur": blur, "lowres": lowres, "occlusion": occlusion, "framedrop": framedrop, "jpeg": jpeg}


def apply(frames, name, level):
    return FUNCS[name](frames, SEVERITIES[name][level])


def random_corrupt(frames, p=0.5, rng=None):
    """Training-time augmentation: corrupt with probability p using a random type/severity."""
    rng = rng or np.random.default_rng()
    if rng.random() >= p:
        return frames
    name = rng.choice(list(FUNCS))
    return apply(frames, name, rng.integers(len(SEVERITIES[name])))


def read_video(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        frames.append(x)
    return np.stack(frames)


def write_video(path, frames, fps=25):
    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for x in frames:
        vw.write(x)
    vw.release()


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    v = read_video(src)
    for name in FUNCS:
        for lvl in range(len(SEVERITIES[name])):
            write_video(out / f"{src.stem}_{name}{lvl}.mp4", apply(v, name, lvl))
    print("frames", v.shape, "->", out)
