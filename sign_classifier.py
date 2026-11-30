"""
sign_classifier.py - isolated sign recognition from keypoint POSITIONS only.

Works with any pose estimator (SMPLest-X, Sapiens, MediaPipe, ...) as long as each video
has a .npz in the shared format:

  kp2d        [T, J, 2]  image pixels            (required for --coords 2d)
  kp3d        [T, J, 3]  any metric 3D frame     (required for --coords 3d)
  conf        [T, J]     optional, 0..1; joints below --min_conf are treated as missing
  joint_names [J]        optional but recommended; "L_Shoulder"/"R_Shoulder" enable
                         shoulder-based normalization, "L_"/"R_" prefixes enable --mirror

Missing joints/frames can be NaN. File name = video file name with .npz instead of .mp4.

Labels and the train/val/test split come from video_info/all_videos.txt
(columns: Participant ID, Video file, Gloss, ASL-LEX Code, Split).

The classifier is trained on the train split of --kp_dir (best epoch chosen on val) and tested on the
test split. With --test_dirs the SAME trained models are also tested, unchanged, on other keypoint folders
(degraded versions of the videos): only the test-split videos are needed there. A test video whose keypoints
are unusable in a degraded folder (no shoulders found in any frame) counts as wrong: the pose model failed.

Examples:
  python sign_classifier.py --data_root dataset --kp_dir keypoints/kp_smplestx --coords 2d --out_dir results/smplestx_2d
  python sign_classifier.py --data_root dataset --kp_dir keypoints/kp_sapiens --out_dir results/sapiens_2d \
      --test_dirs resolution_96=keypoints/kp_sapiens_resolution_96 fps_5=keypoints/kp_sapiens_fps_5

Outputs in --out_dir: results.json, per_sign_test.csv, confusion_test.npy, model_seed*.pt and, with
--test_dirs, degraded.csv (accuracy per scenario and seed) and degraded_predictions.csv (per video).
"""
import argparse
import csv
import json
import os
import os.path as osp
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

T = 64  # every clip is resampled to this many frames


# ------------------------------------------------------------------ preprocessing
def load_keypoints(path, coords, min_conf):
    d = np.load(path, allow_pickle=False)
    key = "kp2d" if coords == "2d" else "kp3d"
    if key not in d.files:
        raise KeyError(f"{path} has no '{key}'")
    kp = d[key].astype(np.float32).copy()                 # [T, J, C]
    if "conf" in d.files:
        kp[d["conf"] < min_conf] = np.nan
    names = [str(n) for n in d["joint_names"]] if "joint_names" in d.files else None
    return kp, names


def normalize(kp, names):
    """Center on the shoulder midpoint and scale by shoulder width (per-video medians,
    so motion relative to the body is kept). Falls back to the mean/std of all points."""
    if names and "L_Shoulder" in names and "R_Shoulder" in names:
        ls, rs = kp[:, names.index("L_Shoulder")], kp[:, names.index("R_Shoulder")]
        if not np.isfinite(ls + rs).all(-1).any():        # no frame with both shoulders: unusable
            return None
        center = np.nanmedian((ls + rs) / 2, axis=0)
        scale = np.nanmedian(np.linalg.norm(ls - rs, axis=-1))
    else:
        center = np.nanmean(kp.reshape(-1, kp.shape[-1]), axis=0)
        scale = np.nanstd(kp)
    if not np.isfinite(scale) or scale < 1e-6:
        return None
    return (kp - center) / scale


def fill_and_resample(x, t_out=T):
    """x: [T, D] with NaNs. Interpolate gaps in time, resample to t_out, never-seen dims -> 0."""
    n, D = x.shape
    t = np.arange(n)
    out = np.zeros((t_out, D), np.float32)
    src = np.linspace(0, n - 1, t_out)
    any_ok = False
    for i in range(D):
        ok = ~np.isnan(x[:, i])
        if ok.sum() >= 2:
            out[:, i] = np.interp(src, t[ok], x[ok, i])
            any_ok = True
        elif ok.sum() == 1:
            out[:, i] = x[ok, i][0]
    return out if any_ok else None


def mirror_perm(names):
    """Index permutation that swaps L_* and R_* joints (None if names don't allow it)."""
    if not names:
        return None
    perm = []
    for n in names:
        if n.startswith("L_"):
            m = "R_" + n[2:]
        elif n.startswith("R_"):
            m = "L_" + n[2:]
        else:
            m = n
        if m not in names:
            return None
        perm.append(names.index(m))
    return perm


# ------------------------------------------------------------------ data
def find_list(data_root):
    """Locate all_videos.txt anywhere under data_root (layouts differ between copies)."""
    hits = sorted(
        osp.join(r, f) for r, _, fs in os.walk(data_root) for f in fs
        if f == "all_videos.txt" and "__MACOSX" not in r
    )
    if not hits:
        raise SystemExit(f"all_videos.txt not found under {data_root}")
    if len(hits) > 1:
        print("several all_videos.txt found, using the first:", *hits, sep="\n  ")
    print("labels/splits from", hits[0])
    return hits[0]


def video_features(path, coords, min_conf):
    """One video -> [T, J*C] normalized, gap-filled, resampled positions; None if unusable."""
    kp, names = load_keypoints(path, coords, min_conf)
    kp = normalize(kp, names)
    if kp is None:
        return None, names
    return fill_and_resample(kp.reshape(len(kp), -1)), names


def index_keypoints(kp_dir):
    """video stem (lower case) -> (folder name, path), any nesting."""
    files = {}
    for root, _, fs in os.walk(kp_dir):
        for fn in fs:
            if fn.endswith(".npz"):
                files[fn[:-4].lower()] = (osp.basename(root), osp.join(root, fn))
    return files


def load_dataset(args):
    with open(find_list(args.data_root), newline="", encoding="utf-8") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    files = index_keypoints(args.kp_dir)

    X, labels, split, who, stems = [], [], [], [], []
    names_ref, missing, bad = None, 0, 0
    for r in rows:
        stem = osp.splitext(r["Video file"])[0].lower()
        if stem not in files:
            missing += 1
            continue
        folder, path = files[stem]
        x, names = video_features(path, args.coords, args.min_conf)
        if names_ref is None:
            names_ref = names
        if x is None:
            bad += 1
            continue
        X.append(x)
        labels.append(r["Gloss"] if args.label == "gloss" else folder)
        split.append(r["Split"].lower())
        who.append(r["Participant ID"])
        stems.append(stem)
    J = X[0].shape[1] // (2 if args.coords == "2d" else 3) if X else 0
    print(f"loaded {len(X)} videos ({J} joints, {args.coords}); {missing} without keypoint file, {bad} unusable")
    if not X:
        raise SystemExit("No usable videos - check --kp_dir and file names.")
    return np.stack(X), np.array(labels), np.array(split), np.array(who), names_ref, np.array(stems)


def check_splits(split, who):
    sets = {s: set(who[split == s]) for s in ("train", "val", "test")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        print(f"participants shared {a}/{b}: {len(sets[a] & sets[b])}")
    for s in sets:
        print(f"  {s}: {(split == s).sum()} videos, {len(sets[s])} participants")


# ------------------------------------------------------------------ model
class SignTransformer(nn.Module):
    def __init__(self, d_in, n_cls, d=192, layers=4, heads=4, drop=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.Dropout(drop))
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, n_cls))

    def forward(self, x):
        return self.head(self.enc(self.inp(x) + self.pos).mean(1))


def augment(xb, C, perm=None):
    """xb: [B, T, J*C] normalized positions. Speed/shift, small rotation+scale, optional mirror."""
    B, Tn, D = xb.shape
    J = D // C
    dev = xb.device
    # time: random speed (0.8-1.2x) and shift
    out = torch.empty_like(xb)
    for i in range(B):
        span = (Tn - 1) * min(1.0, np.random.uniform(0.8, 1.2))
        start = np.random.uniform(0, Tn - 1 - span)
        idx = torch.linspace(start, start + span, Tn, device=dev)
        lo = idx.floor().long().clamp(0, Tn - 1)
        hi = (lo + 1).clamp(max=Tn - 1)
        w = (idx - lo).unsqueeze(1)
        out[i] = xb[i, lo] * (1 - w) + xb[i, hi] * w
    p = out.view(B, Tn, J, C)
    # space: rotation about the camera axis (+-10 deg) and scale (0.9-1.1)
    ang = torch.empty(B, device=dev).uniform_(-0.17, 0.17)
    c, s = torch.cos(ang), torch.sin(ang)
    sc = torch.empty(B, device=dev).uniform_(0.9, 1.1)
    x0, y0 = p[..., 0].clone(), p[..., 1].clone()
    p[..., 0] = (c[:, None, None] * x0 - s[:, None, None] * y0) * sc[:, None, None]
    p[..., 1] = (s[:, None, None] * x0 + c[:, None, None] * y0) * sc[:, None, None]
    if C == 3:
        p[..., 2] = p[..., 2] * sc[:, None, None]
    # mirror: flip x and swap left/right joints, for half the batch
    if perm is not None:
        m = torch.rand(B, device=dev) < 0.5
        if m.any():
            q = p[m][:, :, perm].clone()
            q[..., 0] = -q[..., 0]
            p[m] = q
    return p.view(B, Tn, D) + 0.01 * torch.randn_like(out)


def topk(logits, y, k):
    k = min(k, logits.shape[1])
    return float((np.argsort(-logits, 1)[:, :k] == y[:, None]).any(1).mean())


def train_one(Xtr, ytr, Xva, yva, n_cls, C, perm, epochs, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SignTransformer(Xtr.shape[2], n_cls).to(dev)
    steps = epochs * int(np.ceil(len(Xtr) / 32))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr_t, ytr_t, Xva_t = (torch.tensor(a, device=dev) for a in (Xtr, ytr, Xva))
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(Xtr_t), device=dev)
        for j in range(0, len(order), 32):
            b = order[j:j + 32]
            loss = lossf(model(augment(Xtr_t[b], C, perm)), ytr_t[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(Xva_t).argmax(1).cpu().numpy() == yva).mean())
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 50 == 0:
            print(f"    seed {seed} epoch {ep+1}: loss {loss.item():.3f}, val top-1 {acc:.3f} (best {best:.3f})")
    model.load_state_dict(best_state)
    return model.eval()


# ------------------------------------------------------------------ main
def score_rows(name, seed, probs, usable, y, n_missing):
    """probs [n_usable, classes] for the usable videos; unusable ones count as wrong."""
    n = len(usable)
    top1 = top5 = 0.0
    if usable.any():
        top1 = topk(probs, y[usable], 1) * usable.sum() / n
        top5 = topk(probs, y[usable], 5) * usable.sum() / n
    return {"scenario": name, "seed": seed, "n_test": n, "n_missing_file": n_missing,
            "n_unusable": int((~usable).sum()), "top1": round(top1, 4), "top5": round(top5, 4)}


def evaluate_dirs(models, dev, test_dirs, stems, y, classes, coords, min_conf, X_clean, out_dir):
    """Test the trained models on the test videos of every folder in test_dirs ("original" = the clean test set)."""
    rows, preds = [], []
    jobs = [("original", None)] + [tuple(t.split("=", 1)) if "=" in t else (osp.basename(t.rstrip("/")), t)
                                   for t in test_dirs]
    for name, kp_dir in jobs:
        if kp_dir is None:
            X, usable, keep = X_clean, np.ones(len(stems), bool), np.ones(len(stems), bool)
        else:
            files = index_keypoints(kp_dir)
            keep = np.array([s in files for s in stems])
            feats = [video_features(files[s][1], coords, min_conf)[0] if s in files else None for s in stems]
            usable = np.array([f is not None for f in feats])[keep]
            X = np.stack([f for f in feats if f is not None]) if usable.any() else None
        yk = y[keep]
        n_missing = int((~keep).sum())
        if n_missing:
            print(f"  {name}: {n_missing} of {len(stems)} test videos have no keypoint file - left out")
        if not keep.any():
            continue
        all_p = []
        for seed, model in enumerate(models):
            p = None
            if X is not None:
                with torch.no_grad():
                    p = torch.softmax(model(torch.tensor(X, device=dev)), 1).cpu().numpy()
                all_p.append(p)
            rows.append(score_rows(name, seed, p, usable, yk, n_missing))
        ens = np.mean(all_p, 0) if all_p else None
        rows.append(score_rows(name, "ensemble", ens, usable, yk, n_missing))
        pred = np.full(len(yk), -1)
        if ens is not None:
            pred[usable] = ens.argmax(1)
        for st, t, pr, u in zip(stems[keep], yk, pred, usable):
            preds.append({"scenario": name, "video": st, "sign": classes[t],
                          "predicted": classes[pr] if pr >= 0 else "", "usable": bool(u), "correct": bool(pr == t)})
        r = [x for x in rows if x["scenario"] == name and x["seed"] != "ensemble"]
        print(f"  {name}: top-1 {np.mean([x['top1'] for x in r]):.3f} (unusable {rows[-1]['n_unusable']})")
    import pandas as pd
    pd.DataFrame(rows).to_csv(osp.join(out_dir, "degraded.csv"), index=False)
    pd.DataFrame(preds).to_csv(osp.join(out_dir, "degraded_predictions.csv"), index=False)
    print("saved degraded.csv, degraded_predictions.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder with video_info/all_videos.txt")
    ap.add_argument("--kp_dir", required=True, help="folder with keypoint .npz files (any nesting)")
    ap.add_argument("--coords", default="2d", choices=["2d", "3d"])
    ap.add_argument("--label", default="gloss", choices=["gloss", "folder"])
    ap.add_argument("--min_conf", type=float, default=0.0,
                    help="0 = keep every detected joint (like-for-like: SMPLest-X confidence is only 0/1)")
    ap.add_argument("--mirror", action="store_true", help="left/right mirror augmentation (needs L_/R_ joint names)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out_dir", default="results/run")
    ap.add_argument("--load_models", action="store_true",
                    help="don't train: load model_seed*.pt from --out_dir and only test (on clean + --test_dirs)")
    ap.add_argument("--test_dirs", nargs="*", default=[],
                    help="NAME=DIR keypoint folders to test the trained models on (test split only)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    X, names, split, who, joint_names, stems = load_dataset(args)
    check_splits(split, who)
    classes = sorted(set(names))
    y = np.array([classes.index(n) for n in names])
    C = 2 if args.coords == "2d" else 3
    perm = mirror_perm(joint_names) if args.mirror else None
    if args.mirror and perm is None:
        print("WARNING: --mirror needs matching L_/R_ joint names; mirroring disabled")
    print(f"{len(classes)} classes, input dim {X.shape[2]}, chance {1/len(classes):.3f}")

    tr, va, te = split == "train", split == "val", split == "test"
    # X is already centred on the shoulders and in shoulder-width units. No per-dimension
    # standardisation: it would break the rotation/mirror augmentation geometry.
    mu, g = np.zeros(X.shape[2], np.float32), 1.0
    Xn = X.astype(np.float32)

    if args.load_models:                      # no training: test the classifiers saved in --out_dir
        import glob
        paths = sorted(glob.glob(osp.join(args.out_dir, "model_seed*.pt")),
                       key=lambda p: int(osp.basename(p)[len("model_seed"):-3]))
        if not paths:
            raise SystemExit(f"--load_models: no model_seed*.pt in {args.out_dir} - train first")
        models = []
        for p in paths:
            ck = torch.load(p, map_location=dev, weights_only=False)
            if list(ck["classes"]) != classes or ck.get("coords", args.coords) != args.coords:
                raise SystemExit(f"{p} was trained on other signs or coords than the keypoints now in {args.kp_dir}: "
                                 "retrain (without --load_models)")
            m = SignTransformer(X.shape[2], len(classes)).to(dev)
            m.load_state_dict(ck["model"])
            models.append(m.eval())
        print(f"loaded {len(models)} saved classifiers from {args.out_dir} (no training)")
        evaluate_dirs(models, dev, args.test_dirs, stems[te], y[te], classes, args.coords, args.min_conf,
                      Xn[te], args.out_dir)
        return

    res = {"kp_dir": args.kp_dir, "coords": args.coords, "label": args.label, "mirror": perm is not None,
           "min_conf": args.min_conf, "epochs": args.epochs,
           "n_classes": len(classes), "n_joints": X.shape[2] // C,
           "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()), "runs": []}

    # pooled-feature baseline (no training loop, seconds)
    try:
        from sklearn.linear_model import LogisticRegression
        pool = lambda A: np.concatenate([A.mean(1), A.std(1)], 1)
        lr = LogisticRegression(max_iter=3000, C=0.5).fit(pool(Xn[tr]), y[tr])
        p = lr.predict_proba(pool(Xn[te]))
        res["baseline_test_top1"], res["baseline_test_top5"] = topk(p, y[te], 1), topk(p, y[te], 5)
        print(f"baseline test top-1 {res['baseline_test_top1']:.3f}, top-5 {res['baseline_test_top5']:.3f}")
    except ImportError:
        print("scikit-learn not installed - baseline skipped")

    all_logits, models = [], []
    for s in range(args.seeds):
        print(f"training seed {s} ...")
        model = train_one(Xn[tr], y[tr], Xn[va], y[va], len(classes), C, perm, args.epochs, s, dev)
        with torch.no_grad():
            lv = model(torch.tensor(Xn[va], device=dev)).cpu().numpy()
            lt = model(torch.tensor(Xn[te], device=dev)).cpu().numpy()
        run = {"seed": s, "val_top1": topk(lv, y[va], 1), "test_top1": topk(lt, y[te], 1),
               "test_top5": topk(lt, y[te], 5)}
        res["runs"].append(run)
        all_logits.append(lt)
        models.append(model)
        print(f"  seed {s}: val {run['val_top1']:.3f} | test top-1 {run['test_top1']:.3f}, top-5 {run['test_top5']:.3f}")
        torch.save({"model": model.state_dict(), "classes": classes, "mu": mu, "scale": g,
                    "coords": args.coords, "joint_names": joint_names, "T": T},
                   osp.join(args.out_dir, f"model_seed{s}.pt"))

    for k in ("test_top1", "test_top5", "val_top1"):
        v = np.array([r[k] for r in res["runs"]])
        res[f"{k}_mean"], res[f"{k}_std"] = float(v.mean()), float(v.std())
    ens = np.mean([torch.softmax(torch.tensor(l), 1).numpy() for l in all_logits], 0)
    res["ensemble_test_top1"], res["ensemble_test_top5"] = topk(ens, y[te], 1), topk(ens, y[te], 5)

    # per-sign accuracy and confusions (ensemble)
    pred, yt = ens.argmax(1), y[te]
    cm = np.zeros((len(classes), len(classes)), int)
    for a, b in zip(yt, pred):
        cm[a, b] += 1
    with open(osp.join(args.out_dir, "per_sign_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sign", "n_test", "accuracy", "most_confused_with"])
        for i, c in enumerate(classes):
            row = cm[i].copy(); n = row.sum(); row[i] = -1
            w.writerow([c, n, f"{cm[i, i] / max(n, 1):.3f}", classes[row.argmax()] if n and row.max() > 0 else ""])
    res["top_confusions_test"] = [f"{classes[a]} -> {classes[b]} ({k})" for (a, b), k in
                                  Counter((a, b) for a, b in zip(yt, pred) if a != b).most_common(10)]
    np.save(osp.join(args.out_dir, "confusion_test.npy"), cm)
    with open(osp.join(args.out_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    if True:  # always write degraded.csv (only "original" when there are no --test_dirs)
        print("testing the trained models on the other keypoint folders (test split):")
        evaluate_dirs(models, dev, args.test_dirs, stems[te], y[te], classes, args.coords, args.min_conf,
                      Xn[te], args.out_dir)

    print(f"\n== {args.coords}, {res['n_joints']} joints, {args.seeds} seeds ==")
    print(f"test top-1 {res['test_top1_mean']:.3f} +- {res['test_top1_std']:.3f} | "
          f"top-5 {res['test_top5_mean']:.3f} +- {res['test_top5_std']:.3f} | "
          f"ensemble top-1 {res['ensemble_test_top1']:.3f}")


if __name__ == "__main__":
    main()
