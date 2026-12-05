"""Evaluate an auto_avsr VSR model on mouth crops under clean + corrupted conditions.

python src/evaluate.py --ckpt checkpoints/vsr_trlrs3_base.pth --data data/crops/grid_test \
    --conditions all --out results/base_grid.csv [--limit N] [--beam 5] [--shard I/N] [--threads T]

--shard I/N processes only clips whose manifest index (after --limit) satisfies index % N == I. Corruptions are
seeded per (clip, condition), so the union of N shards equals an unsharded run; combine with src/merge_shards.py
(src/eval_parallel.sh does both).
"""
import argparse
import csv
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "auto_avsr"))
sys.path.insert(0, str(ROOT / "src"))

import corrupt  # noqa: E402
from wer import wer  # noqa: E402
from datamodule.transforms import TextTransform  # noqa: E402
from espnet.nets.batch_beam_search import BatchBeamSearch  # noqa: E402
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402
from espnet.nets.scorers.length_bonus import LengthBonus  # noqa: E402

SEED = 1234
CONDITIONS = ["clean"] + [f"{n}{l}" for n in corrupt.FUNCS for l in range(len(corrupt.SEVERITIES[n]))]

TRANSFORM = torch.nn.Sequential(
    torchvision.transforms.CenterCrop(88),
    torchvision.transforms.Normalize(0.421, 0.165),
)


def norm_text(s):
    return " ".join(re.sub(r"[^A-Z0-9' ]", " ", s.upper()).replace("'", "").split())


def load_model(ckpt_path, device, n_tokens):
    model = E2E(n_tokens, "video", ctc_weight=0.1)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in ("state_dict", "model_state_dict", "model"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    if all(k.startswith("model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    model.load_state_dict(sd)
    return model.eval().to(device)


def make_decoder(model, token_list, beam):
    odim = model.odim
    scorers = model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = LengthBonus(len(token_list))
    weights = {"decoder": 0.9, "ctc": 0.1, "lm": 0.0, "length_bonus": 0.0}
    return BatchBeamSearch(beam_size=beam, vocab_size=len(token_list), weights=weights, scorers=scorers,
                           sos=odim - 1, eos=odim - 1, token_list=token_list, pre_beam_score_key="decoder")


@torch.no_grad()
def infer(model, decoder, tt, frames, device, dec_device):
    x = torch.from_numpy(frames).float().div(255.0).unsqueeze(1)  # T,1,H,W
    x = TRANSFORM(x).unsqueeze(0).to(device)
    feat = model.encoder(model.proj_encoder(model.frontend(x)), None)[0].squeeze(0).to(dec_device)
    hyp = decoder(feat)[0].asdict()
    ids = torch.tensor([int(t) for t in hyp["yseq"][1:]])
    return tt.post_process(ids).replace("<eos>", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--conditions", default="all", help="'all' or comma list e.g. clean,blur0,jpeg1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu",
                    help="device for frontend+encoder")
    ap.add_argument("--dec_device", default="cpu", help="device for beam search (auto_avsr CTC scorer is CPU/CUDA only)")
    ap.add_argument("--shard", default=None, help="I/N: only clips with index %% N == I (applied after --limit)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (set when running shards in parallel)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    conds = CONDITIONS if a.conditions == "all" else a.conditions.split(",")
    data = Path(a.data)
    with open(data / "manifest.csv") as f:
        items = list(csv.DictReader(f))[: a.limit]
    if a.shard:
        si, sn = (int(v) for v in a.shard.split("/"))
        assert 0 <= si < sn, f"bad --shard {a.shard}"
        items = items[si::sn]
        print(f"shard {si}/{sn}: {len(items)} clips", flush=True)

    tt = TextTransform()
    device = torch.device(a.device)
    model = load_model(a.ckpt, device, len(tt.token_list))
    decoder = make_decoder(model, tt.token_list, a.beam)
    dec_device = torch.device(a.dec_device)
    model.decoder.to(dec_device); model.ctc.to(dec_device)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for it in items:
        clip = np.load(data / f"{it['id']}.npy")
        ref = norm_text(it["transcript"])
        for c in conds:
            if c == "clean":
                fr = clip
            else:
                name, lvl = c[:-1], int(c[-1])
                # same seed per (clip, condition) for every model
                rng = np.random.default_rng([SEED, zlib.crc32(f"{it['id']}|{c}".encode())])
                fn = corrupt.FUNCS[name]
                arg = corrupt.SEVERITIES[name][lvl]
                fr = fn(clip, arg, rng) if name in ("occlusion", "framedrop") else fn(clip, arg)
            hyp = norm_text(infer(model, decoder, tt, np.ascontiguousarray(fr, dtype=np.uint8), device, dec_device))
            rows.append({"condition": c, "id": it["id"], "ref": ref, "hyp": hyp, "clip_wer": round(wer([ref], [hyp]), 4)})
            print(f"[{c}] {it['id']} | REF: {ref} | HYP: {hyp}", flush=True)
    dt = time.time() - t0
    n = len(items) * len(conds)
    print(f"{n} decodes in {dt:.1f}s ({dt / max(n, 1):.2f}s/decode, beam={a.beam}, device={device}, dec_device={dec_device})")

    write_rows(rows, out)
    if a.shard:  # per-shard summaries are meaningless; src/merge_shards.py writes the real one
        print("wrote", out)
        return
    write_summary(rows, conds, out)


def write_rows(rows, out):
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "id", "ref", "hyp", "clip_wer"])
        w.writeheader(); w.writerows(rows)


def write_summary(rows, conds, out):
    """Corpus-level WER per condition over all rows (+ corrupt_avg), written to <out stem>_summary.csv."""
    out = Path(out)
    summ = []
    for c in conds:
        r = [x for x in rows if x["condition"] == c]
        summ.append((c, wer([x["ref"] for x in r], [x["hyp"] for x in r])))
    cw = [v for c, v in summ if c != "clean"]
    if cw:
        summ.append(("corrupt_avg", float(np.mean(cw))))
    sp = out.with_name(out.stem + "_summary.csv")
    with open(sp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "wer"])
        for c, v in summ:
            w.writerow([c, f"{v:.4f}"]); print(f"{c:12s} {v:.4f}")
    print("wrote", out, sp)


if __name__ == "__main__":
    main()
