"""
make_examples.py - side-by-side example videos: what a sign looks like after compression / downscaling, and what each
pose model + classifier recognised in it.

1. Pick examples from the results (writes results/examples/examples.csv):
     python make_examples.py --select
   Categories (only test videos all three models get right on clean video):
     robust     - every model still right at every compression level up to CRF 49
     fragile    - every model already wrong at CRF 43 or milder
     downscale  - SMPLest-X right at 96p but wrong at CRF 47, which is about the same file size
2. Render them (or any test videos you name):
     python make_examples.py                                  # every video in examples.csv
     python make_examples.py --videos 5952691413724642-suspect --levels original compression_43 resolution_96

The degraded frames come from degradations.py (scenario_frames), exactly what the pose models saw. Downscaled levels are
scaled back up with nearest-neighbour for display, so the real pixel size stays visible. Output per video in
results/examples/: <video>.mp4 (grid, loops the sign) and <video>.png (middle frame, for slides).
"""
import argparse
import glob
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from degradations import encode, load_setup, load_tests, make_scenarios, scenario_frames, select_videos

MODELS = ["mediapipe", "sapiens", "smplestx"]
SHORT = {"mediapipe": "MP", "sapiens": "Sap", "smplestx": "SMX"}
RES = Path("results/model_comparison")
OUT = Path("results/examples")
DEFAULT_LEVELS = ["original", "compression_33", "compression_43", "compression_47", "compression_51", "resolution_96"]
TILE_W = 400                                        # display width of one tile (height follows the aspect ratio)
GREEN, RED, GREY, WHITE, BLACK = (60, 170, 60), (40, 40, 210), (150, 150, 150), (255, 255, 255), (0, 0, 0)


def load_predictions():
    p = pd.concat([pd.read_csv(RES / m / "degraded_predictions.csv").assign(model=m) for m in MODELS if (RES / m).is_dir()])
    p["video"] = p.video.str.lower()
    return p


def select(pred, per_category=3):
    """Pick a few examples per category, each from a different signer and sign where possible."""
    info = pd.read_csv([q for q in glob.glob("dataset/**/all_videos.txt", recursive=True) if "MACOSX" not in q][0])
    signer = dict(zip(info["Video file"].str[:-4].str.lower(), info["Participant ID"]))
    w = pred.pivot_table(index="video", columns=["model", "scenario"], values="correct", aggfunc="first")
    crfs = sorted({int(s.split("_")[1]) for s in pred.scenario.unique() if s.startswith("compression_")})

    def first_fail(m, v):
        for c in crfs:
            k = (m, f"compression_{c}")
            if k in w.columns and w.loc[v, k] == False:
                return c
        return 99

    rows = []
    for v in w.index:
        if not all(w.loc[v, (m, "original")] == True for m in MODELS):
            continue
        ff = {m: first_fail(m, v) for m in MODELS}
        r = {"video": v, "sign": pred[pred.video == v].sign.iloc[0], "signer": signer.get(v, ""),
             **{f"first_wrong_crf_{SHORT[m]}": ff[m] for m in MODELS}}
        smx96, smx47 = ("smplestx", "resolution_96"), ("smplestx", "compression_47")
        r["smx_96_right"] = bool(w.loc[v, smx96]) if smx96 in w.columns else None
        r["smx_crf47_right"] = bool(w.loc[v, smx47]) if smx47 in w.columns else None
        rows.append(r)
    r = pd.DataFrame(rows)
    ff = r[[c for c in r.columns if c.startswith("first_wrong_crf_")]]
    cats = {
        "robust": r[ff.min(1) >= 51].assign(score=-ff.mean(1)),
        "fragile": r[ff.max(1) <= 43].assign(score=ff.mean(1)),
        "downscale": r[(r.smx_96_right == True) & (r.smx_crf47_right == False)].assign(score=r["first_wrong_crf_SMX"]),
    }
    chosen, used = [], set()
    for cat, d in cats.items():
        signers, signs, n = set(), set(), 0
        for _, x in d.sort_values("score").iterrows():
            if x.signer in signers or x.sign in signs or x.video in used:
                continue
            chosen.append({"category": cat, **x.drop("score").to_dict()})
            signers.add(x.signer); signs.add(x.sign); used.add(x.video); n += 1
            if n == per_category:
                break
        print(f"{cat}: {len(d)} candidate videos, picked {n}")
    out = pd.DataFrame(chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "examples.csv", index=False)
    print(out.to_string(index=False))
    return out


def label(img, lines):
    """Text lines in a dark strip ABOVE the frame (so nothing in the picture is covered): [(text, colour), ...] per line."""
    h = 22 * len(lines) + 8
    strip = np.full((h, img.shape[1], 3), 30, np.uint8)
    for i, parts in enumerate(lines):
        x = 8
        for text, col in parts:
            cv2.putText(strip, text, (x, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 12
    return np.vstack([strip, img])


def level_title(s, kbps):
    if s == "original":
        t = "original"
    elif s.startswith("compression_"):
        t = f"CRF {s.split('_')[1]}"
    elif s.startswith("resolution_"):
        t = f"{s.split('_')[1]}p"
    else:
        t = s
    return t + (f"  {kbps:.0f} kbit/s" if kbps else "")


def render(video, levels, pred, kbps, cols=3):
    setup = load_setup()
    scen = {s["scenario"]: s for s in make_scenarios(load_tests(), list(load_tests()), setup["random_seeds"])}
    vids = {Path(v["path"]).stem.lower(): v for v in select_videos(setup["videos"])}
    v = vids[video.lower()]
    tiles, sign = [], None
    for lv in levels:
        frames, fps = scenario_frames(v["path"], v["video"], setup["preprocess"], scen[lv])
        h0, w0 = frames[0].shape[:2]
        if not tiles:                                   # tile height from the first level, same for every tile
            th = round(TILE_W * h0 / w0 / 2) * 2
        interp = cv2.INTER_NEAREST if w0 < TILE_W else cv2.INTER_AREA
        frames = [cv2.resize(f, (TILE_W, th), interpolation=interp) for f in frames]
        if not tiles:
            pass
        p = pred[(pred.video == video.lower()) & (pred.scenario == lv)].set_index("model")
        sign = sign or (pred[pred.video == video.lower()].sign.iloc[0])
        parts = []
        for m in MODELS:
            if m in p.index:
                ok = bool(p.loc[m, "correct"])
                guess = p.loc[m, "predicted"] if isinstance(p.loc[m, "predicted"], str) else "no person"
                parts.append((f"{SHORT[m]} {'ok' if ok else guess}", GREEN if ok else RED))
            else:
                parts.append((f"{SHORT[m]} -", GREY))
        title = [(level_title(lv, kbps.get((video.lower(), lv))), WHITE), (f"{w0}x{h0}", GREY)]
        tiles.append((frames, fps, [title, parts]))
    n = max(len(t[0]) for t in tiles)
    th = tiles[0][0][0].shape[0]
    rows = -(-len(tiles) // cols)
    out = []
    for i in range(n):
        th2 = th + 52                                       # frame + two label lines
        grid = np.full((rows * th2, cols * TILE_W, 3), 30, np.uint8)
        for k, (frames, fps, lines) in enumerate(tiles):
            f = frames[min(int(i * len(frames) / n), len(frames) - 1)]          # same moment in every tile (fps tests)
            r, c = divmod(k, cols)
            grid[r * th2:(r + 1) * th2, c * TILE_W:(c + 1) * TILE_W] = label(f, lines)
        out.append(grid)
    OUT.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", video)
    encode(out, tiles[0][1], OUT / f"{name}.mp4", "libx264", ["-pix_fmt", "yuv420p", "-crf", "16"])
    cv2.imwrite(str(OUT / f"{name}.png"), out[n // 2])
    print(f"{video} ({sign}) -> {OUT / name}.mp4 / .png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="pick examples from the results into results/examples/examples.csv")
    ap.add_argument("--per_category", type=int, default=3)
    ap.add_argument("--videos", nargs="*", help="test video names (file name without .mp4); default: examples.csv")
    ap.add_argument("--levels", nargs="*", default=DEFAULT_LEVELS)
    args = ap.parse_args()
    pred = load_predictions()
    if args.select:
        select(pred, args.per_category)
        if not args.videos:
            return
    kbps = {}
    f = Path("results/bitrate/bitrate_per_video.csv")
    if f.exists():
        b = pd.read_csv(f)
        b["stem"] = b.video.str.split("__", n=1).str[1].str.lower()
        kbps = {(s, sc): k for s, sc, k in zip(b.stem, b.scenario, b.kbps)}
    videos = args.videos or pd.read_csv(OUT / "examples.csv").video.tolist()
    for v in videos:
        render(v, args.levels, pred, kbps)


if __name__ == "__main__":
    main()
