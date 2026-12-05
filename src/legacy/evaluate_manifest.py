"""Evaluate an Auto-AVSR VSR checkpoint (pretrained release or a src/finetune.py best.pth) on a manifest.

Examples (from the project root):
  # clean test WER of a fine-tuned model
  .venv/Scripts/python src/evaluate.py --ckpt runs/ft_p05/best.pth
  # zero-shot pretrained model, blur severity level 1, Auto-AVSR beam search
  .venv/Scripts/python src/evaluate.py --ckpt checkpoints/vsr_trlrs3_base.pth --corruption blur --level 1 \
      --decode beam --beam-size 40
  # all corruptions x levels in one go, results appended to a CSV
  .venv/Scripts/python src/evaluate.py --ckpt runs/ft_p05/best.pth --corruption all --results-csv results/grid_c.csv

--corruption/--level use corrupt.apply(frames, name, level) on the uint8 96x96 crop before
the center crop + normalization, i.e. corrupt.SEVERITIES[name][level] (deterministic: the
occlusion box / frame-drop pattern use corrupt.py's fixed default RNG seed).
Decoding: att = batched greedy attention decoder (fast); ctc = greedy CTC;
beam = Auto-AVSR's beam search (decoder 0.9 + CTC prefix 0.1, no LM, one clip at a time).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import vsr_common as vc  # noqa: E402
from corrupt import SEVERITIES  # noqa: E402
from wer import wer as compute_wer  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default=str(vc.ROOT / "data" / "processed" / "GRID" / "test.csv"))
    ap.add_argument("--corruption", default="none", choices=["none", "all"] + list(SEVERITIES))
    ap.add_argument("--level", type=int, default=None,
                    help="severity index into corrupt.SEVERITIES[name] (default: all levels)")
    ap.add_argument("--decode", default="att", choices=["att", "ctc", "beam"])
    ap.add_argument("--beam-size", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-clips", type=int, default=0, help="evaluate the first N clips only (0 = all)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--no-amp", action="store_true", help="fp32 encoder (default: bf16 autocast on CUDA)")
    ap.add_argument("--hyps-dir", default=None, help="write per-clip path,ref,hyp CSVs here")
    ap.add_argument("--results-csv", default=None, help="append one row per condition here")
    ap.add_argument("--tag", default="", help="free-form label stored in --results-csv")
    return ap.parse_args(argv)


def conditions(args):
    if args.corruption == "none":
        return [None]
    names = list(SEVERITIES) if args.corruption == "all" else [args.corruption]
    out = [None] if args.corruption == "all" else []
    for n in names:
        levels = [args.level] if args.level is not None else range(len(SEVERITIES[n]))
        out += [(n, int(lv)) for lv in levels]
    return out


def run(model, text, rows, cond, args, device):
    ds = vc.CropDataset(rows, text, train=False, fixed_corruption=cond)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=vc.collate,
                                     num_workers=args.num_workers, pin_memory=device == "cuda")
    t0 = time.time()
    refs, hyps, paths = vc.evaluate_loader(model, dl, text, device, method=args.decode,
                                           amp=not args.no_amp, beam_size=args.beam_size,
                                           log_every=20 if args.decode == "beam" else 0)
    return compute_wer(refs, hyps), refs, hyps, paths, time.time() - t0


def main(argv=None):
    args = parse_args(argv)
    device = vc.pick_device(args.device)
    text = vc.TextTransform()
    model = vc.load_model(args.ckpt, text, device).eval()
    rows = vc.read_manifest(args.manifest)
    if args.max_clips:
        rows = rows[:args.max_clips]
    print(f"{args.ckpt}: {len(rows)} clips from {args.manifest}, decode={args.decode}", flush=True)

    results = []
    for cond in conditions(args):
        name = "clean" if cond is None else f"{cond[0]}{cond[1]}"
        w, refs, hyps, paths, dt = run(model, text, rows, cond, args, device)
        sev = None if cond is None else SEVERITIES[cond[0]][cond[1]]
        res = {"ckpt": args.ckpt, "manifest": args.manifest, "condition": name,
               "corruption": cond[0] if cond else "none", "level": cond[1] if cond else "",
               "severity_param": sev if sev is not None else "", "decode": args.decode,
               "beam_size": args.beam_size if args.decode == "beam" else "", "n_clips": len(refs),
               "wer": round(w, 6), "seconds": round(dt, 1), "tag": args.tag}
        results.append(res)
        print(f"[{name}] WER {w:.4f}  ({len(refs)} clips, {dt:.0f}s)  e.g. '{refs[0]}' -> '{hyps[0]}'", flush=True)
        if args.hyps_dir:
            Path(args.hyps_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(args.hyps_dir) / f"{name}.csv", "w", newline="", encoding="utf8") as f:
                cw = csv.writer(f)
                cw.writerow(["path", "ref", "hyp"])
                cw.writerows(zip(paths, refs, hyps))
        if args.results_csv:
            p = Path(args.results_csv)
            p.parent.mkdir(parents=True, exist_ok=True)
            new = not p.exists()
            with open(p, "a", newline="", encoding="utf8") as f:
                cw = csv.DictWriter(f, fieldnames=list(res))
                if new:
                    cw.writeheader()
                cw.writerow(res)
    print(json.dumps([{k: r[k] for k in ("condition", "wer", "n_clips")} for r in results]))
    return results


if __name__ == "__main__":
    main()
