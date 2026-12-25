"""The bidirectional cross-attention transformer and the four baselines it is compared with."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2 as T

from .data import CLASSES, Schema

BACKBONE = "vit_small_patch16_224"
WEIGHTS_URL = (
    "https://storage.googleapis.com/vit_models/augreg/"
    "S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0"
    "--imagenet2012-steps_20k-lr_0.03-res_224.npz"
)
IMAGE_SIZE, GRID, TOKEN_DIM = 224, 14, 384
KINDS = ("clinical", "image", "concat", "metablock", "xattn")

_to_tensor = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize([0.5] * 3, [0.5] * 3)]
eval_transform = T.Compose([T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True), *_to_tensor])
train_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.18), antialias=True),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(0.2, 0.2, 0.15, 0.03),
    *_to_tensor,
])


class ImageEncoder(nn.Module):
    """Vision Transformer pretrained on ImageNet; returns 14 x 14 = 196 patch tokens."""

    def __init__(self, weights: str | Path | None = None):
        super().__init__()
        self.vit = timm.create_model(BACKBONE, pretrained=False, num_classes=0)
        if weights:
            weights = Path(weights)
            if not weights.exists():
                weights.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(WEIGHTS_URL, weights)
            self.vit.load_pretrained(str(weights))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.vit.forward_features(images)[:, 1:]

    def unfreeze_last(self, n: int) -> None:
        """Train the last n of 12 blocks; the rest keep their ImageNet weights."""
        self.requires_grad_(False)
        if n:
            for block in self.vit.blocks[-n:]:
                block.requires_grad_(True)
            self.vit.norm.requires_grad_(True)


class ClinicalEncoder(nn.Module):
    """One token per clinical field. A blank field gets a learned "missing" token of its own."""

    def __init__(self, schema: Schema, dim: int):
        super().__init__()
        self.numeric = [f.numeric for f in schema.fields]
        self.embed = nn.ModuleList(
            nn.Linear(1, dim) if f.numeric else nn.Embedding(len(f.choices), dim) for f in schema.fields
        )
        self.missing = nn.Parameter(torch.randn(len(schema.fields), dim) * 0.02)
        self.field = nn.Parameter(torch.randn(len(schema.fields), dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, blank: torch.Tensor) -> torch.Tensor:
        columns = [
            emb(x[:, j : j + 1]) if num else emb(x[:, j].long())
            for j, (emb, num) in enumerate(zip(self.embed, self.numeric))
        ]
        tokens = torch.where(blank.unsqueeze(-1), self.missing, torch.stack(columns, 1))
        return self.norm(tokens + self.field)


class Attention(nn.Module):
    """softmax(Q K^T / sqrt(d)) V, with the queries from one set of tokens and K, V from another."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        def split(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        k, v = self.kv(context).chunk(2, -1)
        out = F.scaled_dot_product_attention(split(self.q(query)), split(k), split(v))
        return self.drop(self.out(out.transpose(1, 2).flatten(2)))


class FeedForward(nn.Sequential):
    def __init__(self, dim: int, dropout: float):
        super().__init__(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim), nn.Dropout(dropout),
        )


class CrossAttentionBlock(nn.Module):
    """Image tokens read clinical tokens and clinical tokens read image tokens, side by side."""

    def __init__(self, dim: int, heads: int, dropout: float, direction: str = "both"):
        super().__init__()
        self.to_image = direction in ("both", "clinical_to_image")
        self.to_clinical = direction in ("both", "image_to_clinical")
        self.norm_i, self.norm_c = nn.LayerNorm(dim), nn.LayerNorm(dim)
        if self.to_image:
            self.attn_i, self.ff_i = Attention(dim, heads, dropout), FeedForward(dim, dropout)
        if self.to_clinical:
            self.attn_c, self.ff_c = Attention(dim, heads, dropout), FeedForward(dim, dropout)

    def forward(self, img: torch.Tensor, cli: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ni, nc = self.norm_i(img), self.norm_c(cli)
        if self.to_image:
            img = img + self.attn_i(ni, nc)
            img = img + self.ff_i(img)
        if self.to_clinical:
            cli = cli + self.attn_c(nc, ni)
            cli = cli + self.ff_c(cli)
        return img, cli


class MetaBlock(nn.Module):
    """Pacheco & Krohling (2021), same formula as the authors' code (github.com/paaatcha/MetaBlock)."""

    def __init__(self, channels: int, clinical: int):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(clinical, channels), nn.BatchNorm1d(channels))
        self.gb = nn.Sequential(nn.Linear(clinical, channels), nn.BatchNorm1d(channels))

    def forward(self, v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(torch.tanh(v * self.fb(u).unsqueeze(-1)) + self.gb(u).unsqueeze(-1))


def one_hot(schema: Schema, x: torch.Tensor, blank: torch.Tensor) -> torch.Tensor:
    """The flat clinical vector the published baselines use; a blank field is all zeros."""
    parts = []
    for j, f in enumerate(schema.fields):
        col = x[:, j : j + 1] if f.numeric else F.one_hot(x[:, j].long(), len(f.choices)).float()
        parts.append(col * ~blank[:, j : j + 1])
    return torch.cat(parts, 1)


class ScreeningNet(nn.Module):
    """One class for every model compared, so that data, training and scoring stay identical."""

    def __init__(
        self, kind: str, schema: Schema, dim: int = 192, depth: int = 2, heads: int = 4,
        dropout: float = 0.3, direction: str = "both",
    ):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown model {kind!r}; choose from {KINDS}")
        self.kind, self.schema = kind, schema
        self.uses_image = kind != "clinical"
        self.uses_clinical = kind != "image"
        n_out = len(CLASSES)
        width = sum(1 if f.numeric else len(f.choices) for f in schema.fields)

        if kind in ("image", "concat", "xattn"):
            self.project = nn.Sequential(nn.Linear(TOKEN_DIM, dim), nn.LayerNorm(dim))
        if kind in ("clinical", "xattn"):
            self.clinical = ClinicalEncoder(schema, dim)
            self.self_norm = nn.LayerNorm(dim)
            self.self_attn, self.self_ff = Attention(dim, heads, dropout), FeedForward(dim, dropout)
        if kind == "concat":
            self.mix = nn.Sequential(nn.Linear(dim + width, dim), nn.GELU())
        if kind == "metablock":
            self.metablock = MetaBlock(TOKEN_DIM, width)
        if kind == "xattn":
            self.blocks = nn.ModuleList(
                CrossAttentionBlock(dim, heads, dropout, direction) for _ in range(depth)
            )
            self.image_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_out))
            self.clinical_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_out))
        out = {"xattn": 2 * dim, "metablock": TOKEN_DIM}.get(kind, dim)
        self.head = nn.Sequential(nn.LayerNorm(out), nn.Dropout(dropout), nn.Linear(out, n_out))

    def encode_clinical(self, x, blank):
        tokens = self.clinical(x, blank)
        normed = self.self_norm(tokens)
        tokens = tokens + self.self_attn(normed, normed)
        return tokens + self.self_ff(tokens)

    def forward(self, tokens, x, blank) -> dict[str, torch.Tensor]:
        """`tokens` are the image encoder's patch tokens (cases x 196 x 384)."""
        if self.kind == "clinical":
            return {"logits": self.head(self.encode_clinical(x, blank).mean(1))}
        if self.kind == "image":
            return {"logits": self.head(self.project(tokens).mean(1))}
        if self.kind == "concat":
            joined = torch.cat([self.project(tokens).mean(1), one_hot(self.schema, x, blank)], 1)
            return {"logits": self.head(self.mix(joined))}
        if self.kind == "metablock":
            gated = self.metablock(tokens.transpose(1, 2), one_hot(self.schema, x, blank))
            return {"logits": self.head(gated.mean(-1))}
        img, cli = self.project(tokens), self.encode_clinical(x, blank)
        out = {"image_logits": self.image_head(img.mean(1)), "clinical_logits": self.clinical_head(cli.mean(1))}
        for block in self.blocks:
            img, cli = block(img, cli)
        out["logits"] = self.head(torch.cat([img.mean(1), cli.mean(1)], 1))
        return out


def enable_dropout(model: nn.Module) -> None:
    """Keep only the dropout layers random, for Monte Carlo dropout."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
