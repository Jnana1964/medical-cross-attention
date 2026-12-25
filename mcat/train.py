"""Train any of the models on one patient-level fold and keep its predictions."""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from . import metrics
from .data import CLASSES, Schema, fill_blanks, modality_dropout, open_image
from .models import (
    GRID, TOKEN_DIM, ImageEncoder, ScreeningNet, enable_dropout, eval_transform, train_transform,
)


@dataclass(frozen=True)
class Config:
    name: str = "xattn"
    kind: str = "xattn"
    field_set: str = "core"
    direction: str = "both"
    modality_dropout: bool = True
    fill_blanks: bool = True      # False lets natural blanks through, which leaks the label
    unfreeze: int = 0             # ViT blocks to fine-tune; needs a GPU when above 0
    epochs: int = 40
    patience: int = 8
    batch_size: int = 64
    lr: float = 3e-4
    backbone_lr: float = 2e-5
    weight_decay: float = 0.05
    side_loss: float = 0.3        # weight of the photo-only and form-only heads
    mc_passes: int = 20
    seed: int = 0


_main = Config()
EXPERIMENTS: dict[str, Config] = {c.name: c for c in [
    # O1 baselines
    replace(_main, name="clinical", kind="clinical"),
    replace(_main, name="image", kind="image"),
    replace(_main, name="concat", kind="concat"),
    replace(_main, name="metablock", kind="metablock"),
    # O2 main model and its one-direction ablations
    _main,
    replace(_main, name="xattn_clinical_to_image", direction="clinical_to_image"),
    replace(_main, name="xattn_image_to_clinical", direction="image_to_clinical"),
    # O3 ablation
    replace(_main, name="xattn_no_modality_dropout", modality_dropout=False),
    # Leak-affected, for comparison with papers that use all 21 fields
    replace(_main, name="clinical_21_leaky", kind="clinical", field_set="full", fill_blanks=False),
    replace(_main, name="xattn_21_leaky", field_set="full", fill_blanks=False),
]}


def load_small(path: Path):
    """Phone photos are huge; shrink them before anything else."""
    photo = open_image(path)
    photo.thumbnail((448, 448))
    return photo


class ImageTokens:
    """Patch tokens for every image, encoded once. Only valid while the encoder is frozen.

    `encoder` replaces the ImageNet one, and `tag` names it so its cache is not mistaken for another's.
    View 0 is the plain photo. Views 1.. are random augmentations, one of which is drawn per use.
    """

    def __init__(self, paths: list[Path], cache: Path, weights: Path, device: str, views: int = 4,
                 encoder: ImageEncoder | None = None, tag: str = ""):
        shape = (views, len(paths), GRID * GRID, TOKEN_DIM)
        done = cache.with_suffix(".done")
        # The marker names the files and shape, so a cache from other images is never reused.
        stamp = f"{shape} {hash_names(paths)} {tag}".strip()
        if not (done.exists() and done.read_text() == stamp):
            cache.parent.mkdir(parents=True, exist_ok=True)
            self.data = np.lib.format.open_memmap(cache, "w+", np.float16, shape)
            encoder = (encoder or ImageEncoder(weights)).eval().to(device)
            torch.manual_seed(0)
            pool = ThreadPoolExecutor()
            for i in range(0, len(paths), 32):
                photos = list(pool.map(load_small, paths[i : i + 32]))
                for v in range(views):
                    tf = train_transform if v else eval_transform
                    batch = torch.stack([tf(p) for p in photos]).to(device)
                    with torch.inference_mode():
                        self.data[v, i : i + len(photos)] = encoder(batch).half().cpu().numpy()
                print(f"\rencoding photos {min(i + 32, len(paths))}/{len(paths)}", end="", flush=True)
            print()
            self.data.flush()
            done.write_text(stamp)
        self.data = np.load(cache, mmap_mode="r")

    def get(self, idx: np.ndarray, rng: np.random.Generator | None = None) -> torch.Tensor:
        view = np.zeros(len(idx), int) if rng is None else rng.integers(0, len(self.data), len(idx))
        return torch.from_numpy(self.data[view, idx].astype(np.float32))


class ImageFiles:
    """Photos read and augmented on the fly, for fine-tuning the encoder."""

    def __init__(self, paths: list[Path], workers: int = 8):
        self.pool = ThreadPoolExecutor(workers)
        self.photos = list(self.pool.map(load_small, paths))

    def get(self, idx: np.ndarray, rng: np.random.Generator | None = None) -> torch.Tensor:
        tf = eval_transform if rng is None else train_transform
        return torch.stack(list(self.pool.map(lambda i: tf(self.photos[i]), idx)))


def hash_names(paths: list[Path]) -> str:
    return hashlib.sha256("\n".join(p.name for p in paths).encode()).hexdigest()[:16]


class Predictor:
    """A trained model with its schema, image encoder and calibrated temperature."""

    def __init__(self, net: ScreeningNet, encoder: ImageEncoder | None, temperature: float, device: str):
        self.net, self.encoder = net.eval().to(device), encoder.eval().to(device) if encoder else None
        self.temperature, self.device = temperature, device

    @classmethod
    def load(cls, path: str | Path, weights: str | Path, device: str = "cpu", with_encoder: bool = True):
        ck = torch.load(path, map_location=device, weights_only=True)
        cfg, schema = Config(**ck["config"]), Schema(ck["config"]["field_set"], ck["stats"])
        net = ScreeningNet(cfg.kind, schema, direction=cfg.direction)
        net.load_state_dict(ck["net"])
        encoder = None
        if with_encoder and net.uses_image:
            encoder = ImageEncoder(weights)
            if ck["encoder"]:
                encoder.load_state_dict(ck["encoder"])
        return cls(net, encoder, ck["temperature"], device)

    @torch.inference_mode()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images.to(self.device))

    @torch.inference_mode()
    def logits(self, tokens, x, blank, batch: int = 256) -> dict[str, np.ndarray]:
        """Raw outputs. `x` and `blank` may be numpy arrays; `tokens` may be one case, shared by all."""
        x, blank = torch.as_tensor(x).to(self.device), torch.as_tensor(blank).to(self.device)
        parts = []
        for i in range(0, len(x), batch):
            xb = x[i : i + batch]
            if tokens is None:
                tb = None
            else:
                tb = tokens.expand(len(xb), -1, -1) if len(tokens) == 1 else tokens[i : i + batch]
                tb = tb.to(self.device)
            parts.append(self.net(tb, xb, blank[i : i + batch]))
        return {k: torch.cat([p[k] for p in parts]).float().cpu().numpy() for k in parts[0]}

    def predict(self, tokens, x, blank, mc_passes: int = 0) -> dict[str, np.ndarray]:
        """Calibrated probabilities; with mc_passes, the average over dropout passes and its spread."""
        plain = self.logits(tokens, x, blank)
        out = {k.replace("logits", "probs"): metrics.softmax(v, self.temperature) for k, v in plain.items()}
        if mc_passes:
            enable_dropout(self.net)
            runs = np.stack([
                metrics.softmax(self.logits(tokens, x, blank)["logits"], self.temperature)
                for _ in range(mc_passes)
            ])
            self.net.eval()
            out["mc_probs"] = runs.mean(0)
            out["entropy"] = metrics.entropy(runs.mean(0))
            # The part of the uncertainty that comes from the model itself (mutual information).
            out["model_uncertainty"] = out["entropy"] - metrics.entropy(runs).mean(0)
        return out


def balanced_loss(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, y, weight=weight)


def train_fold(cfg: Config, df: pd.DataFrame, images, fold: dict, out: Path, weights: Path, device: str) -> dict:
    """Train on fold["train"], choose the epoch on fold["val"], predict fold["test"] once."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    start = time.time()
    schema = Schema(cfg.field_set).fit(df.iloc[fold["train"]])
    x_all, blank_all = schema.encode(df)
    y_all = df["label"].to_numpy()
    tr, va = fold["train"], fold["val"]
    net = ScreeningNet(cfg.kind, schema, direction=cfg.direction).to(device)

    fine_tune = net.uses_image and cfg.unfreeze > 0
    encoder = None
    groups = [{"params": net.parameters(), "lr": cfg.lr}]
    if fine_tune:
        encoder = ImageEncoder(weights).to(device)
        encoder.unfreeze_last(cfg.unfreeze)
        groups.append({"params": [p for p in encoder.parameters() if p.requires_grad], "lr": cfg.backbone_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    steps = max(1, len(tr) // cfg.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, [g["lr"] for g in groups], total_steps=cfg.epochs * steps, pct_start=0.1)

    counts = np.bincount(y_all[tr], minlength=len(CLASSES))
    weight = torch.tensor(len(tr) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=device)

    def tokens_for(idx, augment=False):
        if not net.uses_image:
            return None
        batch = images.get(idx, rng if augment else None).to(device)
        return encoder(batch) if fine_tune else batch

    def run(idx):
        """Logits without dropout, in batches."""
        net.eval()
        parts = []
        with torch.inference_mode():
            for i in range(0, len(idx), 128):
                j = idx[i : i + 128]
                parts.append(net(tokens_for(j), torch.from_numpy(x_all[j]).to(device),
                                 torch.from_numpy(blank_all[j]).to(device)))
        return {k: torch.cat([p[k] for p in parts]).float().cpu() for k in parts[0]}

    best, best_loss, best_epoch, history = None, np.inf, 0, []
    for epoch in range(cfg.epochs):
        net.train()
        order = rng.permutation(tr)
        x_tr, blank_tr = x_all[order], blank_all[order]
        if cfg.fill_blanks:
            x_tr, blank_tr = fill_blanks(x_tr, blank_tr, rng), np.zeros_like(blank_tr)
        total = 0.0
        for s in range(steps):
            part = slice(s * cfg.batch_size, (s + 1) * cfg.batch_size)
            x = torch.from_numpy(x_tr[part]).to(device)
            blank = torch.from_numpy(blank_tr[part]).to(device)
            y = torch.from_numpy(y_all[order[part]]).to(device)
            if cfg.modality_dropout and net.uses_clinical:
                blank = modality_dropout(blank)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                res = net(tokens_for(order[part], augment=True), x, blank)
                loss = balanced_loss(res["logits"], y, weight)
                if "image_logits" in res:
                    loss = loss + cfg.side_loss * (
                        balanced_loss(res["image_logits"], y, weight)
                        + balanced_loss(res["clinical_logits"], y, weight))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            optimiser.step()
            schedule.step()
            total += loss.item()
        val_logits = run(va)["logits"]
        val_loss = balanced_loss(val_logits, torch.from_numpy(y_all[va]), weight.cpu()).item()
        history.append({"epoch": epoch, "train_loss": total / steps, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = ({k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()} if fine_tune else None)
        elif epoch - best_epoch >= cfg.patience:
            break

    net.load_state_dict(best[0])
    if fine_tune:
        encoder.load_state_dict(best[1])
    temperature = metrics.fit_temperature(run(va)["logits"].numpy(), y_all[va])
    predictor = Predictor(net, encoder, temperature, device)
    result = {"config": asdict(cfg), "best_epoch": best_epoch, "seconds": round(time.time() - start, 1)}
    arrays = {}
    for split in ("val", "test"):
        idx = fold[split]
        with torch.inference_mode():
            tokens = None
            if net.uses_image:
                tokens = torch.cat([tokens_for(idx[i : i + 128]).cpu() for i in range(0, len(idx), 128)])
        arrays |= {f"{split}_{k}": v for k, v in predictor.predict(tokens, x_all[idx], blank_all[idx], cfg.mc_passes).items()}
        arrays |= {f"{split}_idx": idx, f"{split}_y": y_all[idx]}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(cfg), "stats": schema.stats, "temperature": temperature,
        "net": best[0], "encoder": best[1], "history": history,
    }, out.with_suffix(".pt"))
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    result |= metrics.scores(arrays["test_probs"], arrays["test_y"])
    return result
