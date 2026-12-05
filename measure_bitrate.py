"""
measure_bitrate.py - how big are the degraded videos? File size and bitrate of every test video in every scenario.

The degradation tests make the videos exactly as degradations.py does for the pose models, but only in memory. This
script re-encodes them to a real file with the SAME settings and measures it, so every scenario gets a bitrate (kbit/s)
and a size relative to the original:

* scenarios whose last filter is a codec (compression, codec, bitrate): that encode IS the file - measured as is
  (same filters, same seed, same ffmpeg settings as f_codec);
* scenarios without a codec (resolution, fps, ...): the degraded frames are encoded with a delivery codec,
  libx264 CRF --delivery_crf (default 23, x264's default), so resolution and fps can be compared by size too;
* "original": the source file as it is on disk.

Needs only ffmpeg (no GPU, no pose model). Use the same machine/ffmpeg as the pose runs if possible: imageio-ffmpeg is
used first, like degradations.py. Finished (video, scenario) pairs are skipped, so it can be stopped and rerun.

  python measure_bitrate.py                         # run_tests of eval_setup.txt, test-split videos
  python measure_bitrate.py --tests compression     # one test only
  python measure_bitrate.py --tests compression --limit 50   # quick look on 50 videos

Output (results/bitrate/): bitrate_per_video.csv (one row per video and scenario) and bitrate_summary.csv
(per scenario: median / mean / quartiles of kbit/s and of size relative to the original).
"""
import argparse
import csv
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from degradations import (apply_filters, encode, even, load_setup, load_tests, make_scenarios, read_video,
                          scenario_rng, select_videos, videos_for_scenario)

FIELDS = ["video", "sign", "scenario", "test", "level", "frames", "fps", "seconds", "width", "height", "bytes",
          "kbps", "size_vs_original", "encoded_as"]


def codec_options(p):
    """Exactly the options f_codec gives ffmpeg."""
    options = ["-pix_fmt", p.get("pix_fmt", "yuv420p")]
    if "crf" in p:
        options += ["-crf", p["crf"]]
    if "bitrate" in p:
        options += ["-b:v", p["bitrate"]]
    return options


def measure(video, scenario, preprocess, delivery_crf, tmp):
    """Returns (bytes, frames, fps, width, height, encoded_as) of one video in one scenario."""
    if not scenario["filters"] and not preprocess:            # the original file itself
        frames, fps = read_video(video["path"])
        h, w = frames[0].shape[:2]
        return os.path.getsize(video["path"]), len(frames), fps, w, h, "source file"
    frames, fps = read_video(video["path"])
    frames, fps = apply_filters(frames, fps, preprocess, np.random.default_rng(0))
    frames = even(frames)
    filters = scenario["filters"]
    last = filters[-1] if filters else None
    rng = scenario_rng(scenario, video["video"])
    if last is not None and last["type"] == "codec":
        frames, fps = apply_filters(frames, fps, filters[:-1], rng)      # everything before the codec step
        frames = even(frames)
        p = {k: str(v) for k, v in last.items() if k != "type"}
        codec, options = p["codec"], codec_options(p)
        how = f"{codec} " + " ".join(options[2:])
    else:
        frames, fps = apply_filters(frames, fps, filters, rng)
        frames = even(frames)
        codec, options = "libx264", ["-pix_fmt", "yuv420p", "-crf", str(delivery_crf)]
        how = f"delivery libx264 crf {delivery_crf}"
    ext = {"libvpx-vp9": ".webm", "mjpeg": ".avi"}.get(codec, ".mp4")
    out = Path(tmp) / f"v{ext}"
    encode(frames, fps, out, codec, options)
    h, w = frames[0].shape[:2]
    return out.stat().st_size, len(frames), fps, w, h, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="*", default=None, help="default: run_tests of eval_setup.txt")
    ap.add_argument("--split", default=None, help="videos to measure (default: degrade_split of eval_setup.txt)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (quick look)")
    ap.add_argument("--delivery_crf", type=int, default=23)
    ap.add_argument("--out", default="results/bitrate")
    args = ap.parse_args()

    setup = load_setup()
    split = args.split or setup["videos"].get("degrade_split")
    scenarios = make_scenarios(load_tests(), args.tests if args.tests is not None else setup["run_tests"],
                               setup["random_seeds"])
    videos = videos_for_scenario(select_videos(setup["videos"]), {"filters": [None]}, split)
    if args.limit:
        videos = videos[:args.limit]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    per_video = out / "bitrate_per_video.csv"

    done = set()
    if per_video.exists():
        old = pd.read_csv(per_video)
        done = set(zip(old.video, old.scenario))
    new_file = not per_video.exists()
    f = open(per_video, "a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new_file:
        w.writeheader()

    orig_kbps = {}
    if per_video.exists() and not new_file:
        o = old[old.scenario == "original"]
        orig_kbps = dict(zip(o.video, o.kbps))
    todo = [(s, v) for s in scenarios for v in videos if (v["video"], s["scenario"]) not in done]
    print(f"{len(videos)} videos x {len(scenarios)} scenarios, {len(todo)} to measure")
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for n, (s, v) in enumerate(todo, 1):
            b, frames, fps, width, height, how = measure(v, s, setup["preprocess"], args.delivery_crf, tmp)
            seconds = frames / fps
            kbps = b * 8 / seconds / 1000
            if s["scenario"] == "original":
                orig_kbps[v["video"]] = kbps
            ref = orig_kbps.get(v["video"])
            w.writerow({"video": v["video"], "sign": v["sign"], "scenario": s["scenario"], "test": s["test"],
                        "level": s["level"], "frames": frames, "fps": round(fps, 3), "seconds": round(seconds, 3),
                        "width": width, "height": height, "bytes": b, "kbps": round(kbps, 2),
                        "size_vs_original": round(kbps / ref, 4) if ref else "", "encoded_as": how})
            if n % 50 == 0 or n == len(todo):
                f.flush()
                print(f"  {n}/{len(todo)} | {s['scenario']} | ~{(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left",
                      flush=True)
    f.close()

    d = pd.read_csv(per_video)
    ref = d[d.scenario == "original"].set_index("video").kbps
    d["size_vs_original"] = d.kbps / d.video.map(ref)             # fill in rows measured before their original
    d.to_csv(per_video, index=False)
    order = {s["scenario"]: i for i, s in enumerate(scenarios)}
    g = d.groupby(["scenario", "test", "level"], dropna=False)
    summary = pd.DataFrame({
        "videos": g.size(),
        "kbps_median": g.kbps.median(), "kbps_q25": g.kbps.quantile(0.25), "kbps_q75": g.kbps.quantile(0.75),
        "kbps_mean": g.kbps.mean(),
        "size_vs_original_median": g.size_vs_original.median(),
        "encoded_as": g.encoded_as.first(),
    }).reset_index()
    summary["order"] = summary.scenario.map(order)
    summary = summary.sort_values("order").drop(columns="order").round(3)
    summary.to_csv(out / "bitrate_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
