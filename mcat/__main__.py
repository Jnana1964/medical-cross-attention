"""Command line: python -m mcat {audit,train,evaluate,ham,app}"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .data import audit, index_images, load_table, make_folds


def main() -> None:
    ap = argparse.ArgumentParser(prog="mcat", description=__doc__)
    ap.add_argument("command", choices=["audit", "train", "evaluate", "ham", "app"])
    ap.add_argument("--data", type=Path, default=Path("data"), help="folder with metadata.csv and the images")
    ap.add_argument("--work", type=Path, default=Path("work"), help="folder for weights, caches, models and results")
    ap.add_argument("--models", nargs="*", help="experiments to train (default: all)")
    ap.add_argument("--folds", type=int, nargs="*", help="which of the five folds to train (default: all)")
    ap.add_argument("--unfreeze", type=int, default=0, help="ViT blocks to fine-tune, 0 to 12; use a GPU above 0")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--overwrite", action="store_true", help="train finished folds again instead of skipping them")
    ap.add_argument("--ham", type=Path, help="folder with the HAM10000 images, labels and lesion groupings")
    ap.add_argument("--local-model", help="name of an Ollama model for the orchestrator, such as llama3.2:3b")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights, runs, results = a.work / "weights/vit_s16.npz", a.work / "runs", a.work / "results"
    n_folds = 5

    if a.command == "app":
        import uvicorn

        from .app import create_app
        uvicorn.run(create_app(a.work / "app", weights, a.local_model), host="127.0.0.1", port=a.port)
        return
    if a.command == "ham":
        from .evaluate import ham10000
        r = ham10000(a.ham, runs, n_folds, weights, device, a.work / "cache/ham.npy")
        results.mkdir(parents=True, exist_ok=True)
        (results / "ham10000.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return

    tables = list(a.data.rglob("metadata.csv"))
    if len(tables) != 1:
        ap.error(f"expected one metadata.csv under {a.data}, found {len(tables)}")
    df = load_table(tables[0])
    if a.command == "audit":
        print(json.dumps(audit(df), indent=1))
        return

    from . import evaluate as ev
    from .train import EXPERIMENTS, ImageFiles, ImageTokens, train_fold

    folds = make_folds(df, n_folds)
    chosen = a.models or list(EXPERIMENTS)
    needs_images = a.command == "evaluate" or any(EXPERIMENTS[m].kind != "clinical" for m in chosen)
    images = paths = None
    if needs_images:
        found = index_images(a.data)
        absent = [i for i in df["img_id"] if i not in found]
        if absent:
            ap.error(f"{len(absent)} images in metadata.csv are not under {a.data}, such as {absent[0]}")
        paths = [found[i] for i in df["img_id"]]
        images = ImageFiles(paths) if a.unfreeze else ImageTokens(paths, a.work / "cache/pad.npy", weights, device)

    if a.command == "train":
        for name in chosen:
            cfg = replace(EXPERIMENTS[name], unfreeze=a.unfreeze)
            cfg = replace(cfg, epochs=a.epochs) if a.epochs else cfg
            for k in a.folds if a.folds else range(n_folds):
                if (runs / name / f"fold{k}.npz").exists() and not a.overwrite:
                    print(f"{name} fold {k}: already trained, skipped", flush=True)
                    continue
                r = train_fold(cfg, df, images, folds[k], runs / name / f"fold{k}", weights, device)
                print(f"{name} fold {k}: balanced accuracy {r['balanced_accuracy']:.3f}, AUROC {r['auroc']:.3f}, "
                      f"melanoma sensitivity {r['melanoma_sensitivity']:.2f}, {r['seconds']:.0f} s", flush=True)
        return

    ft = a.unfreeze > 0
    r = {"audit": audit(df), "comparison": ev.compare_models(df, runs, n_folds), "calibration": ev.calibration(runs, n_folds)}
    print("models compared", flush=True)
    r["missing_data"] = ev.missing_data(df, images, runs, n_folds, weights, device, ft)
    print("missing data done", flush=True)
    r["referral"] = ev.referral(df, folds, runs, n_folds, weights, device)
    r["skin_types"] = ev.skin_types(df, runs, n_folds)
    r["questions"] = ev.questions(df, images, folds, runs, n_folds, weights, device, ft)
    print("agents done", flush=True)
    r["explanations"] = ev.explanations(df, paths, runs, weights, device)
    results.mkdir(parents=True, exist_ok=True)
    ev.tables(r, results)
    ev.charts(r, results)
    ev.export_app_model(df, folds, runs, a.work / "app")
    print(f"Results are in {results}. The web app's model is in {a.work / 'app'}.")


if __name__ == "__main__":
    main()
