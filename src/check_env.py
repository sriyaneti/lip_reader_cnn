"""Environment sanity check: CUDA + Auto-AVSR LRS3 VSR model.

Usage (from project root):
    .venv/Scripts/python src/check_env.py [--ckpt checkpoints/vsr_trlrs3_base.pth]

Checks:
  1. torch sees the GPU and a matmul runs on it (sm_120 / Blackwell support).
  2. Builds the Auto-AVSR VSR model (E2E, modality="video") exactly as
     third_party/auto_avsr/lightning.py does, loads the checkpoint and reports
     missing/unexpected keys.
  3. Runs frontend -> proj_encoder -> encoder on a dummy clip of
     B x T x C x H x W = 1 x 75 x 1 x 88 x 88 (the frontend transposes to
     B x C x T x H x W internally) and reports shapes + peak GPU memory.
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO_AVSR = os.path.join(ROOT, "third_party", "auto_avsr")
sys.path.insert(0, AUTO_AVSR)

from datamodule.transforms import TextTransform  # noqa: E402
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402


def check_cuda():
    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(dev)} | capability sm_{''.join(map(str, torch.cuda.get_device_capability(dev)))}")
    print(f"arch list in this build: {torch.cuda.get_arch_list()}")
    a = torch.randn(1024, 1024, device=dev)
    b = torch.randn(1024, 1024, device=dev)
    c = a @ b
    torch.cuda.synchronize()
    ref = (a.cpu() @ b.cpu())
    err = (c.cpu() - ref).abs().max().item()
    print(f"matmul on cuda OK, max abs diff vs CPU = {err:.3e}")
    return dev


def build_model(ckpt_path, dev):
    text_transform = TextTransform()
    odim = len(text_transform.token_list)
    model = E2E(odim, "video", ctc_weight=0.1)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Built E2E(video), odim={odim}, params={n_params:.1f}M")

    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
        res = model.load_state_dict(ckpt, strict=False)
        print(f"Loaded {ckpt_path}")
        print(f"  missing keys ({len(res.missing_keys)}): {res.missing_keys[:10]}")
        print(f"  unexpected keys ({len(res.unexpected_keys)}): {res.unexpected_keys[:10]}")
    else:
        print(f"WARNING: checkpoint not found at {ckpt_path}; using random weights")
    return model.to(dev).eval(), text_transform


@torch.no_grad()
def forward_dummy(model, dev, T=75):
    torch.cuda.reset_peak_memory_stats(dev)
    x = torch.randn(1, T, 1, 88, 88, device=dev)
    t0 = time.time()
    feat = model.frontend(x)
    proj = model.proj_encoder(feat)
    enc, _ = model.encoder(proj, None)
    ctc_logits = model.ctc.ctc_lo(enc)
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"input            {tuple(x.shape)}")
    print(f"frontend out     {tuple(feat.shape)}")
    print(f"proj_encoder out {tuple(proj.shape)}")
    print(f"encoder out      {tuple(enc.shape)}")
    print(f"ctc logits       {tuple(ctc_logits.shape)}")
    print(f"forward time {dt * 1000:.0f} ms (first call, includes cuDNN warmup)")
    print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated(dev) / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved(dev) / 2**20:.0f} MiB)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "vsr_trlrs3_base.pth"))
    args = p.parse_args()
    dev = check_cuda()
    model, _ = build_model(args.ckpt, dev)
    forward_dummy(model, dev)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
