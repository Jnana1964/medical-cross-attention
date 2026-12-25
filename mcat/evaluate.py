"""Every experiment in the report, run on the saved fold models. Test patients are only ever scored."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import metrics
from .agents import AnswerModel, Policy, decide_referral, expected_gain, save_setup
from .data import CANCER_IDX, CLASSES, MEL_IDX, open_image
from .explain import faithfulness
from .models import eval_transform
from .train import EXPERIMENTS, Predictor

COMPARED = ["clinical", "image", "concat", "metablock", "xattn"]


def load_folds(runs: Path, name: str, n: int) -> list[dict] | None:
    files = [runs / name / f"fold{k}.npz" for k in range(n)]
    if not all(f.exists() for f in files):
        return None
    return [dict(np.load(f)) for f in files]


def mean_sd(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1))}
            for k in keys}


def pooled(folds: list[dict], n: int, key: str = "test_probs") -> np.ndarray:
    """Out-of-fold predictions put back in table order: every image scored once, by a model that never saw its patient."""
    out = np.full((n, len(CLASSES)), np.nan)
    for f in folds:
        out[f["test_idx"]] = f[key]
    if np.isnan(out).any():
        raise AssertionError("Some images were never tested.")
    return out


def compare_models(df: pd.DataFrame, runs: Path, n_folds: int) -> dict:
    """O1 and O2: every trained model, and the main model's margin over each of the others."""
    y, patients = df["label"].to_numpy(), df["patient_id"].to_numpy()
    out, probs = {"models": {}, "xattn_minus": {}}, {}
    for name in EXPERIMENTS:
        folds = load_folds(runs, name, n_folds)
        if folds is None:
            continue
        probs[name] = pooled(folds, len(df))
        out["models"][name] = mean_sd([metrics.scores(f["test_probs"], f["test_y"]) for f in folds])
        out["models"][name]["recall_per_class"] = metrics.per_class_recall(probs[name], y)
    for name in probs:
        if name != "xattn" and "xattn" in probs:
            out["xattn_minus"][name] = metrics.bootstrap_difference(probs["xattn"], probs[name], y, patients)
    return out


def predictors(runs: Path, name: str, n_folds: int, weights: Path, device: str, encoder: bool = False):
    return [Predictor.load(runs / name / f"fold{k}.pt", weights, device, encoder) for k in range(n_folds)]


def test_tokens(predictor, images, idx):
    """Tokens from the frozen cache, or from this fold's own fine-tuned encoder."""
    if predictor.encoder is None:
        return images.get(idx)
    return torch.cat([predictor.encode(images.get(idx[i : i + 64])).cpu() for i in range(0, len(idx), 64)])


def missing_data(df, images, runs, n_folds, weights, device, fine_tuned, levels=(0, 0.25, 0.5, 0.75, 1), repeats=3) -> dict:
    """O3: hide a share of the clinical fields of every test case and score again."""
    out = {}
    for name in ["clinical", "concat", "metablock", "xattn", "xattn_no_modality_dropout"]:
        if load_folds(runs, name, n_folds) is None:
            continue
        rows = {level: [] for level in levels}
        for k, pred in enumerate(predictors(runs, name, n_folds, weights, device, fine_tuned)):
            f = np.load(runs / name / f"fold{k}.npz")
            idx, y = f["test_idx"], f["test_y"]
            tokens = test_tokens(pred, images, idx) if pred.net.uses_image else None
            x, blank = pred.net.schema.encode(df.iloc[idx])
            n_fields = x.shape[1]
            for level in levels:
                accs = []
                for r in range(1 if level in (0, 1) else repeats):
                    rng = np.random.default_rng([k, r])  # same hidden fields for every model
                    order = rng.random(x.shape).argsort(1)
                    hidden = blank | (order < round(level * n_fields))
                    p = pred.predict(tokens, x, hidden)["probs"]
                    accs.append(metrics.scores(p, y)["balanced_accuracy"])
                rows[level].append(np.mean(accs))
        out[name] = {str(lv): {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for lv, v in rows.items()}
    return out


def fit_setup(pred: Predictor, saved, df: pd.DataFrame, train_idx) -> tuple[Policy, AnswerModel]:
    """Referral limits from validation patients, answer frequencies from training patients."""
    x, blank = pred.net.schema.encode(df.iloc[train_idx])
    return (Policy.fit(saved["val_mc_probs"], saved["val_entropy"], saved["val_y"]),
            AnswerModel.fit(pred.net.schema, x, blank, df["label"].to_numpy()[train_idx]))


def questions(df, images, folds, runs, n_folds, weights, device, fine_tuned, max_cases=150, steps=4) -> dict:
    """O4: start with an empty form and reveal answers one at a time, best question against random question."""
    results = {"best": [], "random": []}
    labels = []
    for k, pred in enumerate(predictors(runs, "xattn", n_folds, weights, device, fine_tuned)):
        f = np.load(runs / "xattn" / f"fold{k}.npz")
        rng = np.random.default_rng(k)
        idx = f["test_idx"]
        # Keep every class represented: melanomas first, then a random sample of the rest.
        mel = idx[df["label"].to_numpy()[idx] == MEL_IDX]
        rest = rng.permutation(np.setdiff1d(idx, mel))[: max_cases - len(mel)]
        idx = np.concatenate([mel, rest])
        _, answers = fit_setup(pred, f, df, folds[k]["train"])
        tokens = test_tokens(pred, images, idx)
        x, real_blank = pred.net.schema.encode(df.iloc[idx])
        names = [fd.name for fd in pred.net.schema.fields]
        labels.append(df["label"].to_numpy()[idx])
        for how in results:
            probs = np.zeros((steps + 1, len(idx), len(CLASSES)))
            for i in range(len(idx)):
                blank = np.ones((1, len(names)), bool)
                trail, asked = [blank.copy()], set()
                for _ in range(steps):
                    if how == "best":
                        gains = expected_gain(pred, answers, tokens[i : i + 1], x[i : i + 1], blank)
                        j = names.index(max((g for g in gains if names.index(g) not in asked), key=gains.get))
                    else:
                        j = int(rng.choice([j for j in range(len(names)) if j not in asked]))
                    asked.add(j)
                    blank[0, j] = real_blank[i, j]  # "don't know" uses up a question
                    trail.append(blank.copy())
                probs[:, i] = pred.predict(tokens[i : i + 1], np.repeat(x[i : i + 1], steps + 1, 0), np.concatenate(trail))["probs"]
            results[how].append(probs)
    y = np.concatenate(labels)
    out = {"cases": len(y)}
    for how, parts in results.items():
        p = np.concatenate(parts, 1)
        out[how] = [{"questions": s, "balanced_accuracy": metrics.scores(p[s], y)["balanced_accuracy"],
                     "entropy": float(metrics.entropy(p[s]).mean())} for s in range(steps + 1)]
    return out


def referral(df, folds, runs, n_folds, weights, device) -> dict:
    """O4: what the rules send to a doctor, and which cancers they miss, against the plain classifier."""
    rows, curves = [], []
    y_all = df["label"].to_numpy()
    for k, pred in enumerate(predictors(runs, "xattn", n_folds, weights, device)):
        f = np.load(runs / "xattn" / f"fold{k}.npz")
        policy, _ = fit_setup(pred, f, df, folds[k]["train"])
        blank_share = pred.net.schema.encode(df.iloc[f["test_idx"]])[1].mean(1)
        p, h, y = f["test_mc_probs"], f["test_entropy"], f["test_y"]
        cancer = np.isin(y, CANCER_IDX)
        sides = [f[f"test_{s}_probs"][:, CANCER_IDX].sum(1) > 0.5 for s in ("image", "clinical")]
        level = np.array([
            decide_referral(p[i], h[i] > policy.uncertainty, sides[0][i] != sides[1][i], False, policy,
                            blank_share[i])["level"]
            for i in range(len(y))])
        # Known limitation: forms here are nearly complete, so the too-few-answers rule hardly ever fires.
        plain = np.isin(p.argmax(1), CANCER_IDX)
        sent = level != "none"
        # A fair rival for the agents: refer equally many cases, picked by cancer probability alone.
        simple = np.zeros(len(y), bool)
        simple[np.argsort(-p[:, CANCER_IDX].sum(1))[: sent.sum()]] = True
        rows.append({
            "classifier_only_sensitivity": plain[cancer].mean(), "classifier_only_specificity": (~plain[~cancer]).mean(),
            "agent_sensitivity": sent[cancer].mean(), "agent_specificity": (~sent[~cancer]).mean(),
            "same_share_by_cancer_probability_alone_sensitivity": simple[cancer].mean(),
            "agent_share_referred": sent.mean(), "agent_share_urgent": (level == "urgent").mean(),
            "melanoma_referred": sent[y == MEL_IDX].mean(), "melanoma_urgent": (level == "urgent")[y == MEL_IDX].mean(),
            "melanoma_missed_count": (~sent[y == MEL_IDX]).sum(), "cancer_missed_count": (~sent[cancer]).sum(),
        })
        curves.append((h, p.argmax(1) != y))
    assert sum(len(c[0]) for c in curves) == len(y_all)
    h, wrong = (np.concatenate([c[i] for c in curves]) for i in (0, 1))
    cover, risk, area = metrics.risk_coverage(h, wrong)
    at = np.linspace(0.1, 1, 19)
    return {
        "rules": mean_sd(rows),
        "melanoma_missed_total": int(sum(r["melanoma_missed_count"] for r in rows)),
        "cancer_missed_total": int(sum(r["cancer_missed_count"] for r in rows)),
        "risk_coverage": {"coverage": at.tolist(), "error_rate": np.interp(at, cover, risk).tolist(),
                          "area": area, "area_if_random": float(wrong.mean())},
    }


def calibration(runs, n_folds) -> dict:
    """Calibration error before and after temperature scaling."""
    out = {}
    for name in COMPARED:
        folds = load_folds(runs, name, n_folds)
        if folds is None:
            continue
        rows = []
        for k, f in enumerate(folds):
            t = torch.load(runs / name / f"fold{k}.pt", weights_only=True)["temperature"]
            logits = np.log(np.clip(f["test_probs"], 1e-12, 1)) * t  # undo the scaling
            rows.append({"before": metrics.calibration_error(metrics.softmax(logits), f["test_y"]),
                         "after": metrics.calibration_error(f["test_probs"], f["test_y"]), "temperature": t})
        out[name] = mean_sd(rows)
    return out


def skin_types(df, runs, n_folds) -> dict:
    """O5: results per recorded Fitzpatrick type. The type is known only for the fully recorded lesions."""
    folds = load_folds(runs, "xattn", n_folds)
    p, y = pooled(folds, len(df)), df["label"].to_numpy()
    out = {}
    for name, types in {"I-II": ["1", "2"], "III": ["3"], "IV": ["4"], "V-VI": ["5", "6"]}.items():
        m = df["fitspatrick"].isin(types).to_numpy()
        cancer = np.isin(y[m], CANCER_IDX)
        called = np.isin(p[m].argmax(1), CANCER_IDX)
        entry = {"images": int(m.sum()), "patients": int(df["patient_id"][m].nunique()), "cancers": int(cancer.sum())}
        if m.sum() >= 50:
            entry |= {"accuracy": float((p[m].argmax(1) == y[m]).mean()),
                      "cancer_sensitivity": float(called[cancer].mean()),
                      "cancer_specificity": float((~called[~cancer]).mean())}
        else:
            entry["note"] = "too few images to score"
        out[name] = entry
    return out


def explanations(df, paths, runs, weights, device, cases=150) -> dict:
    """O5: heatmap faithfulness on the first fold's test patients."""
    pred = Predictor.load(runs / "xattn" / "fold0.pt", weights, device)
    idx = np.load(runs / "xattn" / "fold0.npz")["test_idx"]
    idx = np.random.default_rng(0).permutation(idx)[:cases]
    photos = torch.stack([eval_transform(open_image(paths[i])) for i in idx])
    x, blank = pred.net.schema.encode(df.iloc[idx])
    return faithfulness(pred, photos, x, blank)


def ham10000(folder: Path, runs: Path, n_folds: int, weights: Path, device: str, cache: Path) -> dict:
    """Domain shift: score HAM10000 dermoscopy photos, one per lesion, on the four shared classes."""
    from .train import ImageTokens
    from .data import index_images

    truth = pd.read_csv(next(folder.rglob("ISIC2018_Task3_Training_GroundTruth.csv")))
    lesions = pd.read_csv(next(folder.rglob("ISIC2018_Task3_Training_LesionGroupings.csv")))[["image", "lesion_id"]]
    shared = {"MEL": "MEL", "BCC": "BCC", "NV": "NEV", "BKL": "SEK"}
    excluded = {c: int(truth[c].sum()) for c in ("AKIEC", "DF", "VASC")}
    t = truth.merge(lesions, on="image", validate="1:1").drop_duplicates("lesion_id")
    t = t[t[list(shared)].sum(axis=1) == 1]
    y = np.array([CLASSES.index(shared[c]) for c in t[list(shared)].idxmax(axis=1)])
    found = index_images(folder)
    photos = [found[f"{i}.jpg"] for i in t["image"]]
    keep = sorted({CLASSES.index(c) for c in shared.values()})
    out = {"lesions": len(t), "excluded_images": excluded,
           "class_counts": {CLASSES[c]: int((y == c).sum()) for c in keep}}
    for name in ("image", "xattn"):
        if load_folds(runs, name, n_folds) is None:
            continue
        rows = []
        for k in range(n_folds):
            file = runs / name / f"fold{k}.pt"
            pred = Predictor.load(file, weights, device)
            tuned = torch.load(file, map_location="cpu", weights_only=True)["encoder"] is not None
            images = ImageTokens(
                photos, cache.with_name(f"ham_{name}_{k}.npy") if tuned else cache, weights, device, views=1,
                encoder=pred.encoder, tag=str(file.stat().st_mtime_ns) if tuned else "")
            x = np.zeros((len(t), len(pred.net.schema.fields)), np.float32)
            # HAM10000 has no symptoms, so the clinical form is entirely blank.
            logits = np.concatenate([
                pred.logits(images.get(np.arange(i, min(i + 256, len(t)))), x[i : i + 256],
                            np.ones_like(x[i : i + 256], bool))["logits"] for i in range(0, len(t), 256)])
            p = np.zeros_like(logits)
            p[:, keep] = metrics.softmax(logits[:, keep], pred.temperature)
            s = metrics.scores(p, y)
            rows.append({m: s[m] for m in ("balanced_accuracy", "macro_f1", "auroc", "melanoma_sensitivity", "melanoma_specificity")})
        out[name] = mean_sd(rows)
    return out


def export_app_model(df, folds, runs: Path, out: Path) -> None:
    """Pick the fold with the lowest validation loss (not test score) and save its referral settings."""
    import shutil

    losses = [min(h["val_loss"] for h in torch.load(runs / "xattn" / f"fold{k}.pt", weights_only=True)["history"])
              for k in range(len(folds))]
    k = int(np.argmin(losses))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(runs / "xattn" / f"fold{k}.pt", out / "model.pt")
    pred = Predictor.load(out / "model.pt", None, with_encoder=False)
    save_setup(out / "setup.json", *fit_setup(pred, np.load(runs / "xattn" / f"fold{k}.npz"), df, folds[k]["train"]))


# ---------------------------------------------------------------- report
INK, QUIET, GRID_LINE = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"


def _axes(width=7, height=3.6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": QUIET,
                         "xtick.color": QUIET, "ytick.color": QUIET, "axes.edgecolor": GRID_LINE})
    fig, ax = plt.subplots(figsize=(width, height), dpi=200, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


LABELS = {
    "clinical": "Clinical only", "image": "Image only", "concat": "Concatenation", "metablock": "MetaBlock",
    "xattn": "Cross-attention (ours)", "xattn_clinical_to_image": "Image reads clinical only",
    "xattn_image_to_clinical": "Clinical reads image only", "xattn_no_modality_dropout": "No modality dropout",
    "clinical_21_leaky": "Clinical only, 21 fields (leak)", "xattn_21_leaky": "Cross-attention, 21 fields (leak)",
}


def charts(results: dict, out: Path) -> None:
    models = results["comparison"]["models"]
    names = [n for n in COMPARED if n in models]
    fig, ax = _axes(height=0.5 * len(names) + 1.2)
    for i, n in enumerate(reversed(names)):
        s = models[n]["balanced_accuracy"]
        ax.barh(i, s["mean"], height=0.5, color=BLUE)
        ax.errorbar(s["mean"], i, xerr=s["sd"], color=INK, lw=1.2, capsize=3)
        ax.text(s["mean"] + s["sd"] + 0.015, i, f"{s['mean']:.3f}", va="center")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in reversed(names)], color=INK)
    ax.axvline(1 / 6, color=QUIET, lw=1, ls=":")
    ax.set(xlim=(0, 1), xlabel="Balanced accuracy on unseen patients (line: 1 SD over folds; dotted: guessing)")
    ax.grid(axis="x", color=GRID_LINE, lw=0.8)
    fig.savefig(out / "models.png")

    def two_lines(series, x_label, y_label, file):
        fig, ax = _axes()
        for (label, xs, ys), colour, marker in zip(series, (BLUE, ORANGE), "os"):
            ax.plot(xs, ys, color=colour, lw=2, marker=marker, ms=6, label=label)
        ax.set(xlabel=x_label, ylabel=y_label)
        ax.set_xticks(series[0][1])
        ax.grid(axis="y", color=GRID_LINE, lw=0.8)
        ax.legend(frameon=False)
        fig.savefig(out / file)

    if "missing_data" in results:
        md = results["missing_data"]
        pair = [("xattn", "With modality dropout"), ("xattn_no_modality_dropout", "Without")]
        two_lines([(lab, [100 * float(k) for k in md[n]], [v["mean"] for v in md[n].values()])
                   for n, lab in pair if n in md],
                  "Clinical fields hidden (%)", "Balanced accuracy", "missing_data.png")
    if "questions" in results:
        q = results["questions"]
        two_lines([(lab, [r["questions"] for r in q[n]], [r["balanced_accuracy"] for r in q[n]])
                   for n, lab in (("best", "Agent's question"), ("random", "Random question"))],
                  "Questions asked, starting from an empty form", "Balanced accuracy", "questions.png")
    if "referral" in results:
        rc = results["referral"]["risk_coverage"]
        fig, ax = _axes()
        ax.plot([100 * c for c in rc["coverage"]], rc["error_rate"], color=BLUE, lw=2)
        ax.set(xlabel="Cases the model answers itself, most certain first (%)", ylabel="Error rate", ylim=(0, None))
        ax.grid(axis="y", color=GRID_LINE, lw=0.8)
        fig.savefig(out / "risk_coverage.png")
    import matplotlib.pyplot as plt

    plt.close("all")


def tables(results: dict, out: Path) -> None:
    rows = []
    for name, s in results["comparison"]["models"].items():
        rows.append({"model": LABELS[name], **{k: f"{v['mean']:.3f} ± {v['sd']:.3f}" for k, v in s.items() if "mean" in v}})
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=1))
