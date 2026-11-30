"""Everything the pose-estimator notebooks share on the video side, so every model gets exactly the same videos.

* `eval_setup.txt` (JSON): which videos, the preprocessing every video gets first, the random seeds, the classifier.
* `tests.txt` (JSON): the degradation tests, read into a variable called TESTS.
* The filter functions are the ones the MediaPipe notebook used before, so a test name and level mean the same
  degradation for every model. Scenario names are "original", "resolution_96", "noise_10_seed0", ...
"""
import hashlib
import itertools
import json
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def ffmpeg():
    """The ffmpeg bundled with the imageio-ffmpeg package first, so every machine encodes with the same ffmpeg
    version and codec builds (system ffmpeg versions differ, and so would the compression artefacts).
    Falls back to ffmpeg from PATH if imageio-ffmpeg is not installed."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("No ffmpeg: pip install imageio-ffmpeg")
        print("imageio-ffmpeg not installed, using system ffmpeg:", exe, "(pip install imageio-ffmpeg for identical results)")
        return exe


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    ok, frame = cap.read()
    while ok:
        frames.append(frame)
        ok, frame = cap.read()
    cap.release()
    if not frames:
        raise IOError(f"Could not read any frames from {path}")
    info = Path(str(path) + ".json")
    if info.exists():
        fps = json.loads(info.read_text())["fps"]
    return frames, float(fps)


def even(frames):
    """Most codecs need an even width and height."""
    h, w = frames[0].shape[:2]
    return [f[: h - h % 2, : w - w % 2] for f in frames]


def encode(frames, fps, path, codec, options):
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", codec, *map(str, options), str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), capture_output=True, check=True)


def save_video(frames, fps, path, codec="ffv1", options=()):
    """ffv1 is lossless, so saving adds no quality loss of its own."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    encode(even(frames), fps, path, codec, options)
    Path(str(path) + ".json").write_text(json.dumps({"fps": fps}))


def f_resolution(frames, fps, p, rng):
    """Downscale to `height` (aspect ratio kept). A video already at or below that height is left as it is:
    upscaling would not make it worse."""
    h, w = frames[0].shape[:2]
    new_h = int(p["height"]) // 2 * 2
    if new_h >= h:
        return frames, fps
    new_w = round(w * new_h / h / 2) * 2
    return [cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA) for f in frames], fps


def f_fps(frames, fps, p, rng):
    """Keep every (fps / new_fps)-th frame. A video already at or below new_fps is left as it is: repeating
    frames to raise the frame rate would not make it worse."""
    new_fps = float(p["fps"])
    if new_fps >= fps:
        return frames, fps
    n = max(1, round(len(frames) * new_fps / fps))
    return [frames[min(int(i * fps / new_fps), len(frames) - 1)] for i in range(n)], new_fps


def f_codec(frames, fps, p, rng):
    """Compress with a real codec and decode again -> genuine compression artefacts."""
    frames = even(frames)
    h, w = frames[0].shape[:2]
    options = ["-pix_fmt", p.get("pix_fmt", "yuv420p")]
    if "crf" in p:
        options += ["-crf", p["crf"]]
    if "bitrate" in p:
        options += ["-b:v", p["bitrate"]]
    ext = {"libvpx-vp9": ".webm", "mjpeg": ".avi"}.get(p["codec"], ".mp4")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / f"video{ext}"
        encode(frames, fps, file, p["codec"], options)
        raw = decode(file)
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)), fps


def decode(file):
    """Decode every stored frame (no frames dropped or duplicated). ffmpeg >= 5.1 calls the option -fps_mode,
    older versions -vsync."""
    for opt in ("-fps_mode", "-vsync"):
        r = subprocess.run([ffmpeg(), "-loglevel", "error", "-i", str(file), opt, "passthrough",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
        if r.returncode == 0:
            return r.stdout
    raise RuntimeError(f"ffmpeg could not decode {file}: {r.stderr.decode()[-300:]}")


def f_blur(frames, fps, p, rng):
    k = int(p["size"]) | 1
    return [cv2.GaussianBlur(f, (k, k), 0) for f in frames], fps


def f_brightness(frames, fps, p, rng):
    """Add `change` to every pixel, clipped to 0-255 (cv2.convertScaleAbs would take the absolute value and turn
    dark pixels bright again for negative changes)."""
    c = float(p["change"])
    return [np.clip(f.astype(np.float32) + c, 0, 255).astype(np.uint8) for f in frames], fps


def f_noise(frames, fps, p, rng):
    s = float(p["sigma"])
    return [np.clip(f + rng.normal(0, s, f.shape), 0, 255).astype(np.uint8) for f in frames], fps


def f_frame_drop(frames, fps, p, rng):
    """Randomly lost frames are replaced by the previous frame (like a stuttering stream)."""
    out = [frames[0]]
    for f in frames[1:]:
        out.append(out[-1] if rng.random() < float(p["probability"]) else f)
    return out, fps


def f_occlusion(frames, fps, p, rng):
    """A black box (size = fraction of the frame) at a random fixed position."""
    h, w = frames[0].shape[:2]
    bh, bw = int(h * p["size"]), int(w * p["size"])
    y, x = rng.integers(0, h - bh + 1), rng.integers(0, w - bw + 1)
    out = [f.copy() for f in frames]
    for f in out:
        f[y:y + bh, x:x + bw] = 0
    return out, fps


FILTERS = {"resolution": f_resolution, "fps": f_fps, "codec": f_codec, "blur": f_blur,
           "brightness": f_brightness, "noise": f_noise, "frame_drop": f_frame_drop, "occlusion": f_occlusion}
RANDOM_FILTERS = {"noise", "frame_drop", "occlusion"}   # different result every time -> one scenario per seed


def apply_filters(frames, fps, filters, rng):
    for spec in filters:
        params = {k: v for k, v in spec.items() if k != "type"}
        frames, fps = FILTERS[spec["type"]](frames, fps, params, rng)
    return frames, fps


def fill_level(obj, level):
    """Replace the word "LEVEL" in the filter settings with the current level."""
    if isinstance(obj, dict):
        return {k: fill_level(v, level) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill_level(v, level) for v in obj]
    return level if obj == "LEVEL" else obj


def load_tests(path="tests.txt"):
    """Read the test definitions (JSON) and check them, so a typo fails here and not hours into a run."""
    tests = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, t in tests.items():
        if not isinstance(t.get("filters"), list) or not t["filters"] or not isinstance(t.get("levels"), list):
            raise ValueError(f"{path}: test {name!r} needs a non-empty \"filters\" list and a \"levels\" list")
        for spec in t["filters"]:
            if spec.get("type") not in FILTERS:
                raise ValueError(f"{path}: test {name!r} uses unknown filter type {spec.get('type')!r}, "
                                 f"available: {sorted(FILTERS)}")
    return tests


def short_hash(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:6]


ORIGINAL = {"scenario": "original", "test": "original", "level": "original", "level_index": -1,
            "order": "", "seed": None, "filters": []}


def make_scenarios(tests, run_tests, seeds):
    """The original video first, then one scenario per level (and per seed for random filters, per order for
    tests with "all_orders"). Same names and fields as `make_scenarios` in the MediaPipe notebooks."""
    unknown = [t for t in run_tests if t not in tests]
    if unknown:
        raise KeyError(f"RUN_TESTS names not found in the tests file: {unknown}, available: {list(tests)}")
    scenarios = [ORIGINAL]
    for test in run_tests:
        t = tests[test]
        for i, level in enumerate(t["levels"]):
            filters = fill_level(t["filters"], level)
            orders = list(itertools.permutations(filters)) if t.get("all_orders") else [filters]
            is_random = any(f["type"] in RANDOM_FILTERS for f in filters)
            for order in orders:
                for seed in (seeds if is_random else [None]):
                    name = f"{test}_{level}"
                    if t.get("all_orders"):
                        name += "_" + "-then-".join(f["type"] for f in order)
                    if seed is not None:
                        name += f"_seed{seed}"
                    scenarios.append({"scenario": name, "test": test, "level": level, "level_index": i,
                                      "order": " > ".join(f["type"] for f in order), "seed": seed,
                                      "filters": list(order)})
    return scenarios


def scenario_folder(s):
    """Folder name of a scenario. The hash of its settings means edited test parameters never reuse old results."""
    return s["scenario"] if not s["filters"] else f"{s['scenario']}_{short_hash([s['filters'], s['seed']])}"


def scenario_rng(s, video_id):
    """Same random numbers per scenario and video as in the MediaPipe notebooks (video_id = "<sign>__<video>")."""
    return np.random.default_rng([s["seed"] or 0, zlib.crc32(video_id.encode())])


def load_setup(path="eval_setup.txt"):
    """Read the shared setup (JSON): videos, preprocess, run_tests, random_seeds, classifier. Checked here so a typo fails early."""
    setup = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in ("videos", "preprocess", "run_tests", "random_seeds", "classifier") if k not in setup]
    if missing:
        raise KeyError(f"{path}: missing {missing}")
    if "folder" not in setup["videos"]:
        raise KeyError(f'{path}: "videos" needs a "folder"')
    for spec in setup["preprocess"]:
        if spec.get("type") not in FILTERS:
            raise ValueError(f"{path}: unknown preprocess filter {spec.get('type')!r}, available: {sorted(FILTERS)}")
    return setup


def load_splits(list_root="dataset"):
    """video stem (lower case) -> "train" / "val" / "test", from all_videos.txt anywhere under list_root."""
    import csv
    hits = sorted(p for p in Path(list_root).rglob("all_videos.txt") if "__MACOSX" not in p.parts)
    if not hits:
        print(f"all_videos.txt not found under {list_root}: no train/val/test split known")
        return {}
    with open(hits[0], newline="", encoding="utf-8") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return {Path(r["Video file"]).stem.lower(): r["Split"].lower() for r in rows}


def videos_for_scenario(videos, scenario, degrade_split="test"):
    """The original runs on every video (the classifier trains on it). A degraded scenario only needs the videos
    the classifier is tested on, so it runs on the `degrade_split` videos only (None = all videos)."""
    if not scenario["filters"] or not degrade_split:
        return videos
    return [v for v in videos if v.get("split") == degrade_split]


def select_videos(cfg):
    """DATA_FOLDER/<sign>/<video>: the folder name is the sign. Same rule as the MediaPipe notebook used:
    signs in alphabetical order, the first `videos_per_sign` videos of each, at most `max_signs` signs.
    With a "signs" list exactly those signs are taken (and "max_signs" is ignored)."""
    root = Path(cfg["folder"])
    if not root.is_dir():
        raise FileNotFoundError(f"Video folder not found: {root.resolve()}\nWorking directory is: {Path.cwd()}")
    wanted = cfg.get("signs") or None
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    if wanted:
        missing = [s for s in wanted if not (root / s).is_dir()]
        if missing:
            raise FileNotFoundError(f"Signs not found in {root}: {missing}")
        folders = [root / s for s in sorted(wanted)]
    splits = load_splits(cfg.get("list_root", "dataset"))
    videos, n_signs = [], 0
    for sign in folders:
        files = [f for f in sorted(sign.iterdir())
                 if f.is_file() and f.suffix.lower() in VIDEO_TYPES and not f.name.startswith(".")]
        if cfg.get("videos_per_sign"):
            files = files[:cfg["videos_per_sign"]]
        if not files:
            continue                                    # skip folders with no videos
        videos += [{"sign": sign.name, "video": f"{sign.name}__{f.stem}", "path": str(f),
                    "split": splits.get(f.stem.lower(), "")} for f in files]
        n_signs += 1
        if cfg.get("max_signs") and not wanted and n_signs == cfg["max_signs"]:
            break
    if not videos:
        raise FileNotFoundError(f"No videos ({', '.join(sorted(VIDEO_TYPES))}) found in {root.resolve()}")
    return videos


def scenario_frames(path, video_id, preprocess, scenario):
    """Frames and fps of one video in one scenario, exactly as the MediaPipe notebook makes them: the preprocessing
    first (its "clean" video), then the scenario filters. Each stage ends with the even-size crop that its lossless
    save applies, so no file has to be written. video_id = "<sign>__<video>" (it seeds the random filters)."""
    frames, fps = read_video(path)
    frames, fps = apply_filters(frames, fps, preprocess, np.random.default_rng(0))
    frames = even(frames)
    if scenario["filters"]:
        frames, fps = apply_filters(frames, fps, scenario["filters"], scenario_rng(scenario, video_id))
        frames = even(frames)
    return frames, fps
