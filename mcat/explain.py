"""Why the model said what it said: a heatmap on the photo and a ranking of the clinical answers."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .models import GRID, IMAGE_SIZE


def grad_cam(predictor, tokens: torch.Tensor, x, blank, target: int) -> np.ndarray:
    """Grad-CAM (Selvaraju et al., 2017) on the 14 x 14 patch tokens. Returns values in 0..1."""
    tokens = tokens.detach().clone().to(predictor.device).requires_grad_(True)
    x, blank = torch.as_tensor(x).to(predictor.device), torch.as_tensor(blank).to(predictor.device)
    with torch.enable_grad():
        score = predictor.net(tokens, x, blank)["logits"][0, target]
        grad = torch.autograd.grad(score, tokens)[0]
    cam = torch.relu((tokens * grad.mean(1, keepdim=True)).sum(-1))[0].detach().cpu().numpy()
    return (cam / cam.max() if cam.max() > 0 else cam).reshape(GRID, GRID)


def heatmap_overlay(photo: Image.Image, cam: np.ndarray, size: int = 448) -> Image.Image:
    """Blend the heatmap over the photo; stronger yellow means more influence."""
    import matplotlib

    base = photo.resize((size, size))
    small = Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    heat = np.asarray(small, np.float32) / 255
    colour = matplotlib.colormaps["viridis"](heat)[..., :3] * 255
    alpha = 0.6 * heat[..., None]
    return Image.fromarray((np.asarray(base) * (1 - alpha) + colour * alpha).astype(np.uint8))


def clinical_factors(predictor, tokens, x: np.ndarray, blank: np.ndarray, target: int) -> list[dict]:
    """Hide each known answer in turn. A positive effect means the answer supported the prediction."""
    known = np.flatnonzero(~blank[0])
    if not len(known):
        return []
    trial_blank = np.repeat(blank, len(known) + 1, 0)
    for row, j in enumerate(known, start=1):
        trial_blank[row, j] = True
    p = predictor.predict(tokens, np.repeat(x, len(trial_blank), 0), trial_blank)["probs"][:, target]
    fields = predictor.net.schema.fields
    effects = [{"field": fields[j].name, "effect": float(p[0] - p[row])} for row, j in enumerate(known, 1)]
    return sorted(effects, key=lambda e: -abs(e["effect"]))


def faithfulness(predictor, images: torch.Tensor, x, blank, share: float = 0.2, repeats: int = 3, seed: int = 0) -> dict:
    """Does the heatmap mark what the model uses?

    Grey out the most highlighted patches of the photo, encode it again, and compare the fall in the
    predicted class with the fall from greying out as many random patches.
    """
    rng = np.random.default_rng(seed)
    k = int(share * GRID * GRID)
    patch = IMAGE_SIZE // GRID

    def without(image, chosen):
        image = image.clone()
        for c in chosen:
            r, q = divmod(int(c), GRID)
            image[:, r * patch : (r + 1) * patch, q * patch : (q + 1) * patch] = 0
        return image

    top_drop, random_drop = [], []
    for i in range(len(images)):
        xi, bi = x[i : i + 1], blank[i : i + 1]
        tokens = predictor.encode(images[i : i + 1])
        p = predictor.predict(tokens, xi, bi)["probs"][0]
        target = int(p.argmax())
        cam = grad_cam(predictor, tokens, xi, bi, target).ravel()
        variants = [without(images[i], np.argsort(-cam)[:k])]
        variants += [without(images[i], rng.choice(GRID * GRID, k, replace=False)) for _ in range(repeats)]
        q = predictor.predict(predictor.encode(torch.stack(variants)), np.repeat(xi, len(variants), 0),
                              np.repeat(bi, len(variants), 0))["probs"][:, target]
        top_drop.append(p[target] - q[0])
        random_drop.append(p[target] - q[1:].mean())
    top_drop, random_drop = np.array(top_drop), np.array(random_drop)
    diff = top_drop - random_drop
    boot = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
    return {
        "cases": len(images), "patches_hidden": k,
        "drop_when_highlighted_hidden": float(top_drop.mean()),
        "drop_when_random_hidden": float(random_drop.mean()),
        "difference": float(diff.mean()),
        "low": float(np.percentile(boot, 2.5)), "high": float(np.percentile(boot, 97.5)),
    }
