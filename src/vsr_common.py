"""Shared pieces for fine-tuning / evaluating Auto-AVSR's visual-only (VSR) model on GRID.

Used by src/finetune.py and src/evaluate.py. Everything here mirrors Auto-AVSR
(third_party/auto_avsr) but avoids importing its datamodule/lightning modules so
we do not depend on pytorch_lightning / torchaudio / torchvision:

  * TextTransform      == datamodule.transforms.TextTransform (same SentencePiece
                          model, same unit dictionary, same token ids)
  * VideoTransform     == datamodule.transforms.VideoTransform ("train": /255,
                          RandomCrop(88), AdaptiveTimeMask(10, 25), Normalize(0.421,
                          0.165); "val"/"test": CenterCrop(88) instead) plus an
                          optional whole-clip horizontal flip for training
  * collate            == datamodule.data_module.collate_pad (inputs padded with 0,
                          targets padded with -1)
  * build_model        == E2E(len(token_list), "video", ctc_weight=0.1) as in
                          lightning.ModelModule
  * beam search        == lightning.get_beam_search_decoder
"""
import csv
import math
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CTC loss etc. fall back to CPU on MPS

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
AUTO_AVSR = ROOT / "third_party" / "auto_avsr"
for _p in (str(SRC), str(AUTO_AVSR)):
    if _p not in sys.path:
        sys.path.append(_p)

from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # noqa: E402
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask  # noqa: E402

SPM_MODEL = AUTO_AVSR / "spm" / "unigram" / "unigram5000.model"
SPM_UNITS = AUTO_AVSR / "spm" / "unigram" / "unigram5000_units.txt"
MEAN, STD = 0.421, 0.165  # Auto-AVSR video normalization (after /255)
CROP = 88


# ----------------------------------------------------------------------------- text
class TextTransform:
    """Same tokenization as Auto-AVSR's TextTransform (blank=0, units 1..5047, eos=5048)."""

    def __init__(self):
        import sentencepiece
        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(SPM_MODEL))
        units = SPM_UNITS.read_text(encoding="utf8").splitlines()
        self.hashmap = {u.split()[0]: u.split()[-1] for u in units}
        self.token_list = ["<blank>"] + list(self.hashmap.keys()) + ["<eos>"]
        assert all(self.token_list[int(i)] == u for u, i in self.hashmap.items()), "unit ids not contiguous"

    def tokenize(self, text):
        pieces = self.spm.EncodeAsPieces(text.upper())
        return torch.tensor([int(self.hashmap.get(p, self.hashmap["<unk>"])) for p in pieces], dtype=torch.long)

    def decode(self, ids):
        ids = [int(i) for i in ids if 0 < int(i) < len(self.token_list) - 1]  # drop blank / eos / pad
        text = "".join(self.token_list[i] for i in ids).replace("<space>", " ")
        return text.replace("▁", " ").strip()


# ----------------------------------------------------------------------------- video
def adaptive_time_mask(x, window=10, stride=25):
    """Copy of Auto-AVSR's AdaptiveTimeMask: x [T, ...] -> up to window frames zeroed per stride frames."""
    cloned = x.clone()
    length = cloned.size(0)
    n_mask = int((length + stride - 0.1) // stride)
    ts = torch.randint(0, window, size=(n_mask, 2))
    for t, t_end in ts:
        if length - t <= 0:
            continue
        t_start = random.randrange(0, length - t)
        if t_start == t_start + t:
            continue
        t_end += t_start
        cloned[t_start:t_end] = 0
    return cloned


def to_gray_u8(frames):
    """(T,H,W) or (T,H,W,3) uint8 -> (T,H,W) uint8 (RGB weights as torchvision Grayscale)."""
    frames = np.asarray(frames)
    if frames.ndim == 4:
        if frames.shape[-1] == 1:
            frames = frames[..., 0]
        else:
            f = frames[..., :3].astype(np.float32)
            frames = np.clip(0.2989 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2] + 0.5, 0, 255).astype(np.uint8)
    assert frames.ndim == 3, f"expected T x H x W crops, got {frames.shape}"
    return frames


class VideoTransform:
    """uint8 (T,H,W) numpy -> float32 tensor (T,1,88,88), Auto-AVSR normalization."""

    def __init__(self, train, hflip_p=0.5, time_mask=True):
        self.train, self.hflip_p, self.time_mask = train, hflip_p, time_mask

    def __call__(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(to_gray_u8(frames))).float().div_(255.0)
        T, H, W = x.shape
        if self.train:  # one crop / flip for the whole clip, like RandomCrop on a T x C x H x W tensor
            i, j = random.randint(0, H - CROP), random.randint(0, W - CROP)
        else:  # torchvision CenterCrop offsets
            i, j = int(round((H - CROP) / 2.0)), int(round((W - CROP) / 2.0))
        x = x[:, i:i + CROP, j:j + CROP]
        if self.train and self.hflip_p > 0 and random.random() < self.hflip_p:
            x = x.flip(-1)
        if self.train and self.time_mask:
            x = adaptive_time_mask(x, 10, 25)  # masked frames are 0 before Normalize, as in Auto-AVSR
        x = (x - MEAN) / STD
        return x.unsqueeze(1).contiguous()


# ----------------------------------------------------------------------------- data
def resolve_path(p, manifest):
    p = Path(p)
    if p.is_absolute():
        return p
    for base in (ROOT, Path(manifest).resolve().parent):
        if (base / p).exists():
            return base / p
    return ROOT / p


def norm_text(s):
    """Same text normalization as src/evaluate.py (Jacky's canonical evaluator)."""
    return " ".join(re.sub(r"[^A-Z0-9' ]", " ", s.upper()).replace("'", "").split())


def read_manifest(manifest):
    """Rows of (abs_path, n_frames, transcript).

    `manifest` is either a crop directory produced by src/preprocess.py (manifest.csv with
    columns id,transcript,num_frames next to <id>.npy) or a CSV file with columns
    path[,n_frames][,transcript] (src/preprocess_grid.py layout).
    """
    from grid import transcript as grid_transcript
    mpath = Path(manifest)
    crop_dir = mpath if mpath.is_dir() else None
    if crop_dir is not None:
        mpath = crop_dir / "manifest.csv"
    rows = []
    with open(mpath, newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if "id" in r and crop_dir is not None or "path" not in r:
                path = (crop_dir or mpath.parent) / f"{r['id']}.npy"
            else:
                path = resolve_path(r["path"], mpath)
            n = r.get("num_frames") or r.get("n_frames") or ""
            n = int(n) if str(n).strip() else -1
            text = r.get("transcript") or grid_transcript(path)
            rows.append((str(path), n, norm_text(text)))
    return rows


_GRID_WORDS = [["BIN", "LAY", "PLACE", "SET"], ["BLUE", "GREEN", "RED", "WHITE"], ["AT", "BY", "IN", "WITH"],
               list("ABCDEFGHIJKLMNOPQRSTUVXYZ"),
               ["ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"],
               ["AGAIN", "NOW", "PLEASE", "SOON"]]


def synthetic_rows(n, seed=0, n_frames=75):
    rng = random.Random(seed)
    return [(f"<synthetic:{i}>", n_frames, " ".join(rng.choice(w) for w in _GRID_WORDS)) for i in range(n)]


class CropDataset(torch.utils.data.Dataset):
    """Preprocessed GRID mouth crops (.npy uint8 T x 96 x 96) + transcripts.

    corrupt_p > 0 : apply corrupt.random_corrupt(frames, p=corrupt_p) on the uint8 crop (training).
    fixed_corruption=(name, level) : apply corrupt.apply(frames, name, level) (evaluation).
    """

    def __init__(self, rows, text, train, corrupt_p=0.0, fixed_corruption=None, hflip_p=0.5, time_mask=True,
                 corrupt_rng=False, paired=False):
        self.rows = rows
        self.paired = paired  # also return the clean view with the same crop / flip / time mask (consistency loss)
        self.targets = [text.tokenize(t) for _, _, t in rows]  # tokenize once; spm stays in the main process
        self.transform = VideoTransform(train, hflip_p=hflip_p, time_mask=time_mask)
        self.corrupt_p = corrupt_p
        self.fixed_corruption = fixed_corruption
        self.corrupt_rng = corrupt_rng

    def __len__(self):
        return len(self.rows)

    def load(self, i):
        path, n, _ = self.rows[i]
        if path.startswith("<synthetic"):
            rng = np.random.default_rng(i)
            return rng.integers(0, 256, size=(n, 96, 96), dtype=np.uint8)
        return np.load(path)

    def __getitem__(self, i):
        frames = to_gray_u8(self.load(i))
        clean = frames
        if self.fixed_corruption is not None:
            from corrupt import apply
            frames = apply(frames, *self.fixed_corruption)
        if self.corrupt_p > 0:
            if self.corrupt_rng:  # random_corrupt's logic, but occlusion/framedrop get a fresh RNG too
                import corrupt
                rng = np.random.default_rng()
                if rng.random() < self.corrupt_p:
                    name = rng.choice(list(corrupt.FUNCS))
                    arg = corrupt.SEVERITIES[name][rng.integers(len(corrupt.SEVERITIES[name]))]
                    fn = corrupt.FUNCS[name]
                    frames = fn(frames, arg, rng) if name in ("occlusion", "framedrop") else fn(frames, arg)
            else:
                from corrupt import random_corrupt
                frames = random_corrupt(frames, p=self.corrupt_p)  # fresh np RNG per call (OS entropy)
        item = {"target": self.targets[i], "text": self.rows[i][2], "path": self.rows[i][0]}
        if self.paired:  # replay the same python-RNG draws so both views share crop, flip and time mask
            state, tstate = random.getstate(), torch.get_rng_state()
            item["input_clean"] = self.transform(clean)
            random.setstate(state)
            torch.set_rng_state(tstate)
        item["input"] = self.transform(frames)
        return item


def collate(batch):
    lengths = [b["input"].shape[0] for b in batch]
    x = batch[0]["input"].new_zeros((len(batch), max(lengths)) + tuple(batch[0]["input"].shape[1:]))
    for k, b in enumerate(batch):
        x[k, :lengths[k]] = b["input"]
    tl = [len(b["target"]) for b in batch]
    y = torch.full((len(batch), max(tl)), -1, dtype=torch.long)
    for k, b in enumerate(batch):
        y[k, :tl[k]] = b["target"]
    out = {"inputs": x, "input_lengths": torch.tensor(lengths), "targets": y,
           "texts": [b["text"] for b in batch], "paths": [b["path"] for b in batch]}
    if "input_clean" in batch[0]:
        xc = torch.zeros_like(x)
        for k, b in enumerate(batch):
            xc[k, :lengths[k]] = b["input_clean"]
        out["inputs_clean"] = xc
    return out


# ----------------------------------------------------------------------------- model
def build_model(text):
    return E2E(len(text.token_list), "video", ctc_weight=0.1)


def load_state(path):
    """Plain state dict (Auto-AVSR release / our best.pth), or a dict wrapping one."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
            ckpt = ckpt[key]
            break
    if any(k.startswith("model.") for k in ckpt):  # Lightning checkpoint of ModelModule
        ckpt = {k[len("model."):]: v for k, v in ckpt.items() if k.startswith("model.")}
    return ckpt


def load_model(path, text, device="cpu"):
    model = build_model(text)
    model.load_state_dict(load_state(path), strict=True)
    return model.to(device)


def autocast_ctx(device, enabled):
    if enabled and torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


# ----------------------------------------------------------------------------- decoding
@torch.no_grad()
def encode(model, x, lengths):
    mask = make_non_pad_mask(lengths).to(x.device).unsqueeze(-2)
    h = model.proj_encoder(model.frontend(x))
    h, _ = model.encoder(h, mask)
    return h, mask


@torch.no_grad()
def encode_target(model, x, lengths):
    """Clean-view target sg[h(x)] for the consistency loss (finetune.py --consistency-weight).

    Same as encode(), but called in the middle of a training step, where the trainable modules are in
    train mode. Two side effects of a plain encode() there are undone:
      * dropout (top Conformer blocks) is switched off, so the target is the clean view's encoder output
        and not a dropout sample of it;
      * BatchNorm running statistics (front-end ResNet, conv module of the trainable Conformer blocks) are
        restored afterwards, so the extra clean pass does not change the eval-time BN statistics (otherwise
        they would be updated twice per micro-batch, once on all-clean data, unlike the lambda = 0 run).
    BatchNorm still normalises with the batch's own statistics, exactly as in the supervised pass.
    """
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.training]
    bn_bufs = [(b, b.clone()) for m in model.modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training for b in m.buffers()]
    for m in dropouts:
        m.eval()
    try:
        return encode(model, x, lengths)
    finally:
        for m in dropouts:
            m.train()
        for b, saved in bn_bufs:
            b.copy_(saved)


@torch.no_grad()
def greedy_attention(model, h, mask, max_len=40):
    """Batched greedy decoding with the attention decoder. Returns list of token-id lists."""
    B = h.size(0)
    ys = torch.full((B, 1), model.sos, dtype=torch.long, device=h.device)
    done = torch.zeros(B, dtype=torch.bool, device=h.device)
    cache = None
    for _ in range(max_len):
        ys_mask = subsequent_mask(ys.size(1), device=h.device).unsqueeze(0)
        logp, cache = model.decoder.forward_one_step(ys, ys_mask, h, mask, cache=cache)
        nxt = logp.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, model.eos), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt == model.eos
        if bool(done.all()):
            break
    out = []
    for row in ys[:, 1:].tolist():
        out.append(row[:row.index(model.eos)] if model.eos in row else row)
    return out


@torch.no_grad()
def greedy_ctc(model, h, lengths):
    best = model.ctc.argmax(h).cpu()
    out = []
    for k, n in enumerate(lengths.tolist()):
        seq, prev = [], None
        for t in best[k, :n].tolist():
            if t != prev and t != model.blank:
                seq.append(t)
            prev = t
        out.append(seq)
    return out


def make_beam_search(model, text, beam_size=40, ctc_weight=0.1, penalty=0.0):
    """Same as lightning.get_beam_search_decoder (decoder + CTC prefix scorer, no LM)."""
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.scorers.length_bonus import LengthBonus
    scorers = model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = LengthBonus(len(text.token_list))
    weights = {"decoder": 1.0 - ctc_weight, "ctc": ctc_weight, "lm": 0.0, "length_bonus": penalty}
    return BatchBeamSearch(beam_size=beam_size, vocab_size=len(text.token_list), weights=weights,
                           scorers=scorers, sos=model.sos, eos=model.eos, token_list=text.token_list,
                           pre_beam_score_key=None if ctc_weight == 1.0 else "decoder")


@torch.no_grad()
def decode_batch(model, batch, text, device, method="att", amp=True, beam=None):
    """Returns hypothesis strings for a collated batch. method: att | ctc | beam."""
    x = batch["inputs"].to(device, non_blocking=True)
    lengths = batch["input_lengths"]
    if method == "beam":
        # Exactly like src/evaluate.py / Auto-AVSR: one unpadded clip at a time, mask=None, then beam search.
        ids = []
        for k, n in enumerate(lengths.tolist()):
            with autocast_ctx(device, amp):
                h = model.encoder(model.proj_encoder(model.frontend(x[k:k + 1, :n])), None)[0]
            hyps = beam(h.squeeze(0).float())
            ids.append([int(t) for t in hyps[0].asdict()["yseq"][1:]])
        return [norm_text(text.decode(s)) for s in ids]
    with autocast_ctx(device, amp):
        h, mask = encode(model, x, lengths)
        if method == "att":
            ids = greedy_attention(model, h, mask)
        elif method == "ctc":
            ids = greedy_ctc(model, h, lengths)
    return [norm_text(text.decode(s)) for s in ids]


def evaluate_loader(model, loader, text, device, method="att", amp=True, beam_size=40, max_batches=0, log_every=0):
    """Decode a whole loader. Returns (refs, hyps, paths)."""
    was_training = model.training
    model.eval()
    beam = make_beam_search(model, text, beam_size=beam_size).to(device).eval() if method == "beam" else None
    refs, hyps, paths = [], [], []
    for b, batch in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        hyps += decode_batch(model, batch, text, device, method=method, amp=amp, beam=beam)
        refs += batch["texts"]
        paths += batch["paths"]
        if log_every and (b + 1) % log_every == 0:
            print(f"  decoded {len(hyps)} clips", flush=True)
    model.train(was_training)
    return refs, hyps, paths


# ----------------------------------------------------------------------------- training helpers
def set_trainable(model, n_blocks=3, frontend_only=False, train_ctc_head=False):
    """Freeze everything, then unfreeze front-end (3D conv + ResNet trunk + 512->768 projection)
    and, unless frontend_only, the top n_blocks Conformer blocks + the encoder's final LayerNorm.
    Returns the list of trainable modules (kept in train mode; frozen ones run in eval mode)."""
    for p in model.parameters():
        p.requires_grad_(False)
    mods = [model.frontend, model.proj_encoder]
    if not frontend_only and n_blocks > 0:
        blocks = list(model.encoder.encoders)
        mods += blocks[len(blocks) - n_blocks:]
        mods.append(model.encoder.after_norm)
    if train_ctc_head:
        mods.append(model.ctc)
    for m in mods:
        for p in m.parameters():
            p.requires_grad_(True)
    return mods


def train_mode(model, trainable_mods):
    """Frozen parts in eval (no BN-stat updates, no dropout); trainable parts in train mode."""
    model.eval()
    for m in trainable_mods:
        m.train()


def enable_grad_checkpointing(model):
    """Activation checkpointing per Conformer block, per decoder block and per ResNet stage.
    Patches instance .forward so state_dict keys are unchanged."""
    from torch.utils.checkpoint import checkpoint

    def wrap(mod, has_cache):
        orig = mod.forward

        def fwd(*args, cache=None, **kw):
            if cache is not None or not torch.is_grad_enabled():
                return orig(*args, cache=cache, **kw) if has_cache else orig(*args, **kw)
            return checkpoint(orig, *args, use_reentrant=False, **kw)
        mod.forward = fwd

    for layer in model.encoder.encoders:
        wrap(layer, True)
    for layer in model.decoder.decoders:
        wrap(layer, True)
    fe = model.frontend
    wrap(fe.frontend3D, False)
    for name in ("layer1", "layer2", "layer3", "layer4"):
        wrap(getattr(fe.trunk, name), False)


def warmup_cosine(step, warmup, total, min_ratio=0.0):
    """LR multiplier: linear warmup to 1, then cosine to min_ratio at `total`."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name

