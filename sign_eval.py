"""Sign recognition under degradation, the same way for every pose model.

For EACH pose model, the same classifier (`sign_classifier.py`: transformer, same settings) is trained on that
model's clean keypoints (official train split, best epoch on val), then tested unchanged on the test-split videos
of the clean folder and of every degraded scenario. One classifier per model, so a model's numbers never depend
on which other models are in the comparison; the architecture, settings, split and videos are identical.

Keypoint folders (all with the same 52 joints, see sign_classifier.ipynb section 1):
  keypoints/kp_<model>/<sign>/<video>.npz              clean (original) videos, all splits
  keypoints/kp_<model>_<scenario>/<sign>/<video>.npz   degraded, test-split videos are enough
Settings come from the "classifier" part of eval_setup.txt.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["model", "scenario", "test", "level", "level_index", "order", "seed"]


def keypoint_dir(kp_root, model, scenario):
    """Clean -> kp_<model> (kp_<model>_original also accepted); degraded -> kp_<model>_<scenario>."""
    root = Path(kp_root)
    if not scenario["filters"]:
        for d in (root / f"kp_{model}", root / f"kp_{model}_original"):
            if d.is_dir():
                return d
        return root / f"kp_{model}"
    return root / f"kp_{model}_{scenario['scenario']}"


def train_and_test(model, scenarios, cfg, kp_root="keypoints", data_root="dataset", out_root="results/model_comparison",
                   python=sys.executable, retrain=False):
    """Test one model's classifier on the clean test videos and every degraded scenario that has keypoints.
    The classifier is trained on the clean keypoints only once: when no saved classifier exists yet in
    out_root/<model>/ or with retrain=True. Otherwise the saved (frozen) classifier is loaded, so adding a new
    test never changes the results of the scenarios already done."""
    clean = keypoint_dir(kp_root, model, scenarios[0])
    if not clean.is_dir():
        raise FileNotFoundError(f"No clean keypoints for {model}: {clean}. Run its pose notebook first.")
    tests, skipped = [], []
    for s in scenarios[1:]:
        d = keypoint_dir(kp_root, model, s)
        (tests if d.is_dir() else skipped).append(f"{s['scenario']}={d}" if d.is_dir() else s["scenario"])
    if skipped:
        print(f"[{model}] no keypoints yet, skipped: {skipped}")
    out = Path(out_root) / model
    load = not retrain and any(out.glob("model_seed*.pt"))
    cmd = [python, "sign_classifier.py", "--data_root", str(data_root), "--kp_dir", str(clean),
           "--coords", cfg.get("coords", "2d"), "--seeds", str(cfg.get("seeds", 3)),
           "--epochs", str(cfg.get("epochs", 200)), "--min_conf", str(cfg.get("min_conf", 0.0)),
           "--label", cfg.get("label", "gloss"), "--out_dir", str(out),
           *(["--mirror"] if cfg.get("mirror") else []), *(["--test_dirs", *tests] if tests else []),
           *(["--load_models"] if load else [])]
    print(f"[{model}] {'saved classifier from ' + str(out) if load else 'training on ' + str(clean)}, "
          f"testing on original + {len(tests)} degraded scenarios")
    subprocess.run(cmd, check=True)
    return out


def status(models, scenarios, kp_root="keypoints"):
    """Before training: how many keypoint files each model has per scenario (clean needs 1348, degraded 535)."""
    rows = []
    for m in models:
        for s in scenarios:
            d = keypoint_dir(kp_root, m, s)
            n = sum(1 for _ in d.rglob("*.npz")) if d.is_dir() else 0
            rows.append({"model": m, "scenario": s["scenario"], "folder": str(d), "files": n})
    t = pd.DataFrame(rows)
    table = t.pivot_table(index="scenario", columns="model", values="files", sort=False)
    clean = t[t.scenario == scenarios[0]["scenario"]].set_index("model").files
    for m, n in clean.items():
        if n == 0:
            print(f"{m}: no clean keypoints yet - it will be skipped")
        elif n < 1348:
            print(f"{m}: only {n} of 1348 clean videos have keypoints - results would not be comparable")
    return table


def collect(models, scenarios, out_root="results/model_comparison"):
    """One row per (model, scenario): accuracy = mean test top-1 over the classifier seeds (+ std, ensemble)."""
    meta = pd.DataFrame([{k: s[k] for k in ("scenario", "test", "level", "level_index", "order", "seed")}
                         for s in scenarios])
    rows = []
    for m in models:
        f = Path(out_root) / m / "degraded.csv"
        if not f.exists():
            print(f"{m}: no {f} - run train_and_test first")
            continue
        d = pd.read_csv(f)
        seeds = d[d.seed.astype(str) != "ensemble"]
        g = seeds.groupby("scenario").agg(accuracy=("top1", "mean"), accuracy_std=("top1", "std"),
                                          top5=("top5", "mean"), n_test=("n_test", "first"),
                                          n_unusable=("n_unusable", "first"), n_missing_file=("n_missing_file", "first"))
        ens = d[d.seed.astype(str) == "ensemble"].set_index("scenario")["top1"].rename("ensemble_accuracy")
        g = g.join(ens).reset_index()
        g.insert(0, "model", m)
        res = Path(out_root) / m / "results.json"
        if res.exists():
            import json
            g["n_classes"] = json.loads(res.read_text())["n_classes"]
        rows.append(g)
    if not rows:
        raise FileNotFoundError("No results yet")
    out = pd.concat(rows).merge(meta, on="scenario", how="left")
    return out.sort_values(["model", "level_index", "test", "order", "seed"]).reset_index(drop=True)


def summarize(summary, limit):
    """Change against each model's own clean accuracy, and per test the most degraded level that still keeps
    `limit` of it (random seeds of the degradation are averaged, filter orders kept apart)."""
    summary = summary.copy()
    summary["level"] = summary["level"].astype(str)
    base = summary[summary.test == "original"].set_index("model")["accuracy"]
    summary["accuracy_delta"] = summary.accuracy - summary.model.map(base)
    summary["accuracy_retained"] = summary.accuracy / summary.model.map(base).replace(0, np.nan)
    curves = (summary[summary.test != "original"]
              .groupby(["model", "test", "order", "level_index", "level"], dropna=False)
              [["accuracy", "accuracy_retained"]].mean().reset_index())
    rows = []
    for (model, test, order), g in curves.groupby(["model", "test", "order"], dropna=False):
        g = g.sort_values("level_index")
        ok = [bool(r >= limit) for r in g.accuracy_retained]
        bad = ok.index(False) if False in ok else None
        rows.append({"model": model, "test": test, "order": order, "limit": f"accuracy >= {limit:.0%} of original",
                     "original_accuracy": round(base[model], 3),
                     "last_ok_level": g.level.iloc[-1] if bad is None else (g.level.iloc[bad - 1] if bad else "none"),
                     "first_bad_level": "none" if bad is None else g.level.iloc[bad],
                     "accuracy_there": None if bad is None else round(g.accuracy.iloc[bad], 3)})
    return summary, pd.DataFrame(rows)
