"""Fine-tune Auto-AVSR's pretrained LRS3 VSR model on GRID mouth crops (GitHub issue #4).

Loss = 0.1 * CTC + 0.9 * label-smoothed attention CE, computed by Auto-AVSR's own
E2E.forward; transcripts tokenized with its SentencePiece unigram5000 model.
Trainable: front-end (3D conv + ResNet-18 + 512->768 projection) + top N Conformer
blocks (+ encoder final LayerNorm); everything else, incl. the decoder, is frozen.

Data: crop dirs from src/preprocess.py (manifest.csv with id,transcript,num_frames + <id>.npy,
uint8 T x 96 x 96); default data/crops/grid_train and data/crops/grid_val. A CSV manifest with
path,n_frames,transcript columns (src/preprocess_grid.py) also works.

Typical runs (from the project root):
  # Baseline 2: clean fine-tune (~45 min on the RTX 5060 incl. validation)
  .venv/Scripts/python src/finetune.py --no-corrupt --max-steps 2500 --val-every 500       --save-ckpt checkpoints/baseline2_clean.pth --out runs/baseline2_clean
  # plain augmentation: corruption-augmented fine-tune, p = 0.5 (same budget)
  .venv/Scripts/python src/finetune.py --corrupt-p 0.5 --max-steps 2500 --val-every 500       --save-ckpt checkpoints/aug_corrupt.pth --out runs/aug_corrupt
  # ours + consistency: same, plus the clean/corrupted consistency loss
  .venv/Scripts/python src/finetune.py --corrupt-p 0.5 --consistency-weight 1.0 --max-steps 2500 --val-every 500       --save-ckpt checkpoints/ours_consistency.pth --out runs/ours_consistency
  # timing: 100 optimizer steps, prints s/step and peak GPU memory, no validation / no checkpoint
  .venv/Scripts/python src/finetune.py --ckpt checkpoints/vsr_trlrs3_base.pth --time-steps 100
  # CPU / Apple-silicon fallback
  .venv/Scripts/python src/finetune.py --ckpt ... --device cpu --frontend-only --batch-size 2

Outputs: --save-ckpt = torch.save(model.state_dict()) of the best-val-WER model (all 250M params,
plain keys; loads in src/evaluate.py). In --out: hparams.json, curve.csv (step, loss, loss_ctc,
loss_att, acc, lr, val_wer), best.json (step + WER of the saved checkpoint), last_val_hyps.csv.
Validation = beam search (beam 5, decoder 0.9 / CTC 0.1), fp32, one clip at a time, same
preprocessing and text normalization as src/evaluate.py, so val WER matches its numbers.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import vsr_common as vc  # noqa: E402
from wer import wer as compute_wer  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data / io")
    g.add_argument("--ckpt", default=str(vc.ROOT / "checkpoints" / "vsr_trlrs3_base.pth"),
                   help="Auto-AVSR VSR weights to start from")
    g.add_argument("--train-data", "--train-manifest", dest="train_data",
                   default=str(vc.ROOT / "data" / "crops" / "grid_train"), help="crop dir or CSV manifest")
    g.add_argument("--val-data", "--val-manifest", dest="val_data",
                   default=str(vc.ROOT / "data" / "crops" / "grid_val"), help="crop dir or CSV manifest")
    g.add_argument("--out", default=str(vc.ROOT / "runs" / "finetune"), help="log dir (hparams.json, curve.csv)")
    g.add_argument("--save-ckpt", default=None,
                   help="where to save the best-val-WER state dict (default: <out>/best.pth)")
    g.add_argument("--val-max-clips", type=int, default=300,
                   help="validate on a fixed (seeded) random subset of this many val clips, 0 = all "
                        "(beam-5 validation costs ~0.5 s/clip on the RTX 5060)")
    g.add_argument("--synthetic", type=int, default=0,
                   help="use N random-noise clips instead of manifests (smoke tests only)")
    g.add_argument("--num-workers", type=int, default=4)

    g = ap.add_argument_group("augmentation")
    g.add_argument("--corrupt-p", type=float, default=0.5, help="prob. of corrupt.random_corrupt per training clip")
    g.add_argument("--no-corrupt", action="store_true", help="clean baseline (same as --corrupt-p 0)")
    g.add_argument("--hflip-p", type=float, default=0.5, help="horizontal flip prob. (0 = Auto-AVSR's exact pipeline)")
    g.add_argument("--no-time-mask", action="store_true")
    g.add_argument("--corrupt-rng", action="store_true",
                   help="pass a fresh RNG to occlusion/framedrop (corrupt.random_corrupt alone uses their fixed "
                        "default seed, so the occlusion box / drop pattern is identical for every clip)")

    g.add_argument("--consistency-weight", type=float, default=0.0,
                   help="lambda of the clean/corrupted consistency loss (0 = off, plain augmentation). Each clip's "
                        "encoder output is pulled toward the encoder output of its own clean view (no gradient "
                        "through the clean view): loss = 0.1*CTC + 0.9*CE + lambda * mean_t ||h_corrupt_t - sg[h_clean_t]||^2")

    g = ap.add_argument_group("model")
    g.add_argument("--n-blocks", type=int, default=3, help="top Conformer blocks to train (of 12)")
    g.add_argument("--frontend-only", action="store_true", help="train only the front-end (+ projection)")
    g.add_argument("--train-ctc-head", action="store_true", help="also train the CTC output layer")
    g.add_argument("--grad-checkpointing", action="store_true")

    g = ap.add_argument_group("optimization")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.03)
    g.add_argument("--warmup-steps", type=int, default=200)
    g.add_argument("--max-steps", type=int, default=3000, help="optimizer steps")
    g.add_argument("--min-lr-ratio", type=float, default=0.01, help="cosine floor as a fraction of --lr")
    g.add_argument("--batch-size", type=int, default=8, help="clips per micro-batch")
    g.add_argument("--accum-steps", type=int, default=4, help="micro-batches per optimizer step")
    g.add_argument("--grad-clip", type=float, default=10.0)
    g.add_argument("--no-amp", action="store_true", help="disable bf16 autocast (CUDA only anyway)")
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    g.add_argument("--seed", type=int, default=0)

    g = ap.add_argument_group("validation / logging")
    g.add_argument("--val-every", type=int, default=250, help="optimizer steps between validations")
    g.add_argument("--val-at-start", action="store_true", help="also validate the pretrained model at step 0")
    g.add_argument("--early-val-step", type=int, default=100,
                   help="one extra quick validation at this step on --early-val-clips clips (0 = off); "
                        "logged to curve.csv as val_wer_early, never used to pick the checkpoint")
    g.add_argument("--early-val-clips", type=int, default=50)
    g.add_argument("--val-decode", default="beam", choices=["att", "ctc", "beam"],
                   help="beam = same beam search as src/evaluate.py (default); att = batched greedy "
                        "attention decoding (much faster, slightly different numbers); ctc = greedy CTC")
    g.add_argument("--val-beam-size", type=int, default=5)
    g.add_argument("--val-batch-size", type=int, default=16)
    g.add_argument("--val-amp", action="store_true", help="bf16 encoder during validation (default fp32)")
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--time-steps", type=int, default=0,
                   help="timing mode: run this many optimizer steps, print s/step + peak GPU memory, then exit")
    g.add_argument("--time-warmup", type=int, default=5, help="steps excluded from the timing average")
    args = ap.parse_args(argv)
    if args.no_corrupt:
        args.corrupt_p = 0.0
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(args, text, device):
    if args.synthetic:
        train_rows = vc.synthetic_rows(args.synthetic, seed=args.seed)
        val_rows = vc.synthetic_rows(max(2, args.synthetic // 4), seed=args.seed + 1)
    else:
        train_rows = vc.read_manifest(args.train_data)
        val_rows = vc.read_manifest(args.val_data) if not args.time_steps else []
    if args.val_max_clips and len(val_rows) > args.val_max_clips:
        val_rows = sorted(random.Random(args.seed).sample(val_rows, args.val_max_clips))
    train_ds = vc.CropDataset(train_rows, text, train=True, corrupt_p=args.corrupt_p,
                              hflip_p=args.hflip_p, time_mask=not args.no_time_mask, corrupt_rng=args.corrupt_rng,
                              paired=args.consistency_weight > 0)
    pin = device == "cuda"
    kw = dict(num_workers=args.num_workers, pin_memory=pin, collate_fn=vc.collate,
              persistent_workers=args.num_workers > 0)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    val_dl = None
    if val_rows:
        val_ds = vc.CropDataset(val_rows, text, train=False)
        # num_workers=0: validation is decode-bound, and on Windows every extra worker process
        # re-imports torch's CUDA DLLs (WinError 1455 "paging file is too small" at the first validation).
        val_dl = torch.utils.data.DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False,
                                             num_workers=0, collate_fn=vc.collate)
    return train_dl, val_dl, len(train_rows), len(val_rows)


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def validate(model, val_dl, text, device, args):
    t0 = time.time()
    refs, hyps, paths = vc.evaluate_loader(model, val_dl, text, device, method=args.val_decode,
                                           amp=args.val_amp, beam_size=args.val_beam_size)
    w = compute_wer(refs, hyps)
    return w, refs, hyps, paths, time.time() - t0


def main(argv=None):
    args = parse_args(argv)
    seed_all(args.seed)
    device = vc.pick_device(args.device)
    amp = (not args.no_amp) and device == "cuda"
    if device != "cuda" and not args.frontend_only:
        print(f"[warn] device={device}: consider --frontend-only (and a small --batch-size) off-GPU", flush=True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    text = vc.TextTransform()
    model = vc.build_model(text)
    if args.ckpt and Path(args.ckpt).exists():
        model.load_state_dict(vc.load_state(args.ckpt), strict=True)
        print(f"loaded {args.ckpt}", flush=True)
    elif args.synthetic:
        print(f"[warn] {args.ckpt} not found; synthetic run with random init", flush=True)
    else:
        raise FileNotFoundError(args.ckpt)
    trainable = vc.set_trainable(model, args.n_blocks, args.frontend_only, args.train_ctc_head)
    if args.grad_checkpointing:
        vc.enable_grad_checkpointing(model)
    model.to(device)
    n_tot, n_tr = vc.count_params(model)
    print(f"params: {n_tot / 1e6:.1f}M total, {n_tr / 1e6:.1f}M trainable", flush=True)

    train_dl, val_dl, n_train, n_val = make_loaders(args, text, device)
    print(f"train clips {n_train} ({len(train_dl)} micro-batches/epoch), val clips {n_val}, "
          f"corrupt_p={args.corrupt_p}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    total = args.time_steps or args.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: vc.warmup_cosine(s, args.warmup_steps, total, args.min_lr_ratio))

    out = Path(args.out)
    save_path = Path(args.save_ckpt) if args.save_ckpt else out / "best.pth"
    timing = args.time_steps > 0
    if not timing:
        out.mkdir(parents=True, exist_ok=True)
        hp = dict(vars(args), save_ckpt=str(save_path), device=device, amp_bf16=amp, params_total=n_tot, params_trainable=n_tr,
                  n_train_clips=n_train, n_val_clips=n_val, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                  effective_batch=args.batch_size * args.accum_steps,
                  loss="0.1*CTC + 0.9*attention(label smoothing 0.1), Auto-AVSR E2E.forward")
        (out / "hparams.json").write_text(json.dumps(hp, indent=2))
        curve_f = open(out / "curve.csv", "w", newline="")
        curve = csv.writer(curve_f)
        # loss_cons (unweighted consistency term) is appended only when it is on, so lambda = 0 runs keep the old format
        curve.writerow(["step", "loss", "loss_ctc", "loss_att", "acc", "lr", "val_wer", "val_wer_early"]
                       + (["loss_cons"] if args.consistency_weight > 0 else []))

    best = float("inf")
    feats = {}
    if args.consistency_weight > 0:  # capture the encoder output of the supervised forward pass
        model.encoder.register_forward_hook(lambda m, i, o: feats.__setitem__("h", o[0]))

    def run_early_val(step):
        if val_dl is None:
            return
        ds = val_dl.dataset
        sub = torch.utils.data.Subset(ds, list(range(min(args.early_val_clips, len(ds)))))
        dl = torch.utils.data.DataLoader(sub, batch_size=args.val_batch_size, shuffle=False, num_workers=0,
                                         collate_fn=vc.collate)
        w, refs, hyps, _, dt = validate(model, dl, text, device, args)
        print(f"[val-early] step {step}: WER {w:.4f} on {len(refs)} clips ({dt:.0f}s)  e.g. "
              f"'{refs[0]}' -> '{hyps[0]}'", flush=True)
        curve.writerow([step, "", "", "", "", "", "", f"{w:.6f}"])
        curve_f.flush()

    def run_val(step):
        nonlocal best
        if val_dl is None:
            return None
        w, refs, hyps, paths, dt = validate(model, val_dl, text, device, args)
        print(f"[val] step {step}: WER {w:.4f} on {len(refs)} clips ({dt:.0f}s)  e.g. "
              f"'{refs[0]}' -> '{hyps[0]}'", flush=True)
        with open(out / "last_val_hyps.csv", "w", newline="", encoding="utf8") as f:
            cw = csv.writer(f)
            cw.writerow(["path", "ref", "hyp"])
            cw.writerows(zip(paths, refs, hyps))
        if w < best:
            best = w
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            (out / "best.json").write_text(json.dumps({"step": step, "val_wer": w, "n_val": len(refs),
                                                       "decode": args.val_decode, "ckpt": str(save_path)}, indent=2))
            print(f"[val] new best -> {save_path}", flush=True)
        curve.writerow([step, "", "", "", "", "", f"{w:.6f}", ""])
        curve_f.flush()
        return w

    if args.val_at_start and not timing:
        run_val(0)

    train_mode(model, trainable)
    it = infinite(train_dl)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    step_times = []
    run = {"loss": 0.0, "loss_ctc": 0.0, "loss_att": 0.0, "acc": 0.0, "n": 0}
    t_start = time.time()
    for step in range(1, total + 1):
        t0 = time.time()
        for _ in range(args.accum_steps):
            batch = next(it)
            x = batch["inputs"].to(device, non_blocking=True)
            y = batch["targets"].to(device, non_blocking=True)
            lens = batch["input_lengths"].to(device)
            with vc.autocast_ctx(device, amp):
                if args.consistency_weight > 0:
                    # Target pass FIRST: no grad, dropout off, BN running stats restored (see vc.encode_target).
                    # It must run before the supervised forward: cuDNN batch norm keeps running_mean/var for its
                    # backward, so touching those buffers between forward and backward raises
                    # "variable needed for gradient computation has been modified by an inplace operation".
                    h_t, mask = vc.encode_target(model, batch["inputs_clean"].to(device, non_blocking=True), lens)
                loss, loss_ctc, loss_att, acc = model(x, lens, y)
                if args.consistency_weight > 0:
                    h_s = feats["h"]  # encoder output of the supervised (corrupted-view) pass just above
                    m = mask.transpose(1, 2).float()  # B x T x 1, valid frames (fp32 so m.sum() is an exact count)
                    loss_cons = (((h_s.float() - h_t.float()) ** 2).sum(-1, keepdim=True) * m).sum() / m.sum()  # per frame
                    loss = loss + args.consistency_weight * loss_cons
                    run["cons"] = run.get("cons", 0.0) + loss_cons.item()
            (loss / args.accum_steps).backward()
            run["loss"] += loss.item()
            run["loss_ctc"] += loss_ctc.item()
            run["loss_att"] += loss_att.item()
            run["acc"] += float(acc)
            run["n"] += 1
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if device == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.time() - t0)

        if step % args.log_every == 0 or step == total:
            n = run["n"]
            lr = opt.param_groups[0]["lr"]
            mem = f"  mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G" if device == "cuda" else ""
            print(f"step {step}/{total}  loss {run['loss'] / n:.3f} (ctc {run['loss_ctc'] / n:.3f}, "
                  f"att {run['loss_att'] / n:.3f}, cons {run.get('cons', 0.0) / n:.4f})  acc {run['acc'] / n:.3f}  lr {lr:.2e}  "
                  f"{np.mean(step_times[-args.log_every:]):.2f}s/step{mem}", flush=True)
            if not timing:
                curve.writerow([step, f"{run['loss'] / n:.5f}", f"{run['loss_ctc'] / n:.5f}",
                                f"{run['loss_att'] / n:.5f}", f"{run['acc'] / n:.5f}", f"{lr:.3e}", "", ""]
                               + ([f"{run['cons'] / n:.5f}"] if args.consistency_weight > 0 else []))
                curve_f.flush()
            run = {k: 0.0 for k in run}
            run["n"] = 0

        if not timing and args.early_val_step and step == args.early_val_step and step % args.val_every:
            run_early_val(step)
            train_mode(model, trainable)
        if not timing and (step % args.val_every == 0 or step == total):
            run_val(step)
            train_mode(model, trainable)

    if timing:
        w = min(args.time_warmup, max(0, len(step_times) - 1))
        sps = float(np.mean(step_times[w:]))
        res = {"steps": total, "s_per_step": sps, "s_per_step_incl_warmup": float(np.mean(step_times)),
               "clips_per_s": args.batch_size * args.accum_steps / sps,
               "batch_size": args.batch_size, "accum_steps": args.accum_steps,
               "grad_checkpointing": args.grad_checkpointing, "n_blocks": 0 if args.frontend_only else args.n_blocks,
               "device": device}
        if device == "cuda":
            res["peak_mem_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
            res["peak_mem_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
        print("[timing] " + json.dumps(res), flush=True)
    else:
        curve_f.close()
        print(f"done in {(time.time() - t_start) / 60:.1f} min; best val WER {best:.4f}", flush=True)


def train_mode(model, trainable):
    vc.train_mode(model, trainable)


if __name__ == "__main__":
    main()
