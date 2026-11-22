"""
smplestx_extract.py - SMPLest-X keypoints for the degraded scenarios, from exactly the same frames as
Sapiens and MediaPipe (degradations.py, eval_setup.txt, tests.txt).

Writes keypoints/kp_smplestx_<scenario>/<sign>/<video>.npz (same 52 joints, kp2d + kp3d, as kp_smplestx) for the
test-split videos (eval_setup.txt -> videos.degrade_split). Same model calls as batch_extract.py: one GPU, largest
person box, batches padded to a fixed size. Finished videos are skipped, so it can be rerun after an interruption.

Run from the SMPLest-X repo root (it needs SMPLest-X's code and weights), pointing at this repo:
  PYTHONPATH=$(pwd):/path/to/saugios-rankos python /path/to/saugios-rankos/smplestx_extract.py \
      --repo /path/to/saugios-rankos --gpu 0
Options: --tests resolution fps (default: run_tests of eval_setup.txt), --include_original (also the clean videos,
normally already in keypoints/kp_smplestx), --batch 32.
"""
import argparse
import os
import os.path as osp
import sys
import time

if "CUDA_VISIBLE_DEVICES" not in os.environ:   # one GPU: DataParallel over several copies the model every batch
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "0"

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

for _name, _typ in [("float", float), ("int", int), ("bool", bool), ("object", object)]:
    if _name not in np.__dict__:
        setattr(np, _name, _typ)

from ultralytics import YOLO
from main.base import Tester
from main.config import Config
from human_models.human_models import SMPLX
from utils.data_utils import process_bbox, generate_patch_image

KEYS = ["smplx_joint_cam", "smplx_joint_proj"]


def build_model(ckpt_name):
    cfg = Config.load_config(osp.join("./pretrained_models", ckpt_name, "config_base.py"))
    cfg.update_config({
        "model": {"pretrained_model_path": osp.join("./pretrained_models", ckpt_name, f"{ckpt_name}.pth.tar")},
        "log": {"exp_name": "smplestx_extract", "log_dir": osp.join("./outputs", "smplestx_extract", "log")},
    })
    cfg.prepare_log()
    SMPLX(cfg.model.human_model_path)
    t = Tester(cfg)
    t._make_model()
    t.model.eval()
    det = YOLO(getattr(cfg.inference.detection, "model_path", "./pretrained_models/yolov8x.pt"))
    return cfg, t.model, det


def run_frames(frames_rgb, fps, cfg, model, detector, batch):
    """Same steps as batch_extract.process_video, on frames already in memory. Returns the raw-output dict."""
    to_tensor = transforms.ToTensor()
    h, w = frames_rgb[0].shape[:2]
    dets = []
    for j in range(0, len(frames_rgb), 32):
        dets += detector.predict(frames_rgb[j:j + 32], device="cuda", classes=0,
                                 conf=cfg.inference.detection.conf, verbose=False)
    crops, has, bboxes = [], [], []
    for img, d in zip(frames_rgb, dets):
        boxes = d.boxes.xyxy.detach().cpu().numpy()
        if len(boxes) == 0:
            has.append(False)
            bboxes.append(np.full(4, np.nan, np.float32))
            continue
        x1, y1, x2, y2 = boxes[int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))]
        bbox = process_bbox(bbox=np.array([x1, y1, x2 - x1, y2 - y1], np.float32), img_width=w, img_height=h,
                            input_img_shape=cfg.model.input_img_shape, ratio=getattr(cfg.data, "bbox_ratio", 1.25))
        patch, _, _ = generate_patch_image(cvimg=img.astype(np.float32), bbox=bbox, scale=1.0, rot=0.0,
                                           do_flip=False, out_shape=cfg.model.input_img_shape)
        crops.append(to_tensor(patch.astype(np.float32)) / 255)
        has.append(True)
        bboxes.append(np.asarray(bbox, np.float32))
    has = np.array(has)
    res = {"frame": np.arange(len(frames_rgb)), "detected": has, "bbox_xywh": np.stack(bboxes),
           "video_fps": np.array(fps), "image_hw": np.array([h, w])}
    outs = {k: [] for k in KEYS}
    for i in range(0, len(crops), batch):
        part = crops[i:i + batch]
        n = len(part)
        part = part + [part[-1]] * (batch - n)
        with torch.no_grad():
            o = model({"img": torch.stack(part).cuda()}, {}, {}, "test")
        for k in KEYS:
            outs[k].append(o[k][:n].float().cpu().numpy())
    for k in KEYS:
        if crops:
            v = np.concatenate(outs[k])
            full = np.full((len(frames_rgb),) + v.shape[1:], np.nan, np.float32)
            full[has] = v
            res[k] = full
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to the saugios-rankos repo")
    ap.add_argument("--ckpt_name", default="smplest_x_h")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tests", nargs="*", default=None)
    ap.add_argument("--include_original", action="store_true")
    args = ap.parse_args()

    repo = osp.abspath(args.repo)
    sys.path.insert(0, repo)
    from degradations import (load_setup, load_tests, make_scenarios, scenario_frames, select_videos,
                              videos_for_scenario)
    from smplestx_to_keypoints import convert, KEEP

    here = os.getcwd()
    os.chdir(repo)                                   # eval_setup.txt paths are relative to the repo
    setup = load_setup("eval_setup.txt")
    tests = load_tests("tests.txt")
    videos = [{**v, "path": osp.join(repo, v["path"])} for v in select_videos(setup["videos"])]
    scenarios = make_scenarios(tests, args.tests if args.tests is not None else setup["run_tests"],
                               setup["random_seeds"])
    os.chdir(here)                                   # SMPLest-X paths are relative to its repo root
    if not args.include_original:
        scenarios = scenarios[1:]

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("GPU:", torch.cuda.get_device_name(0))
    cfg, model, detector = build_model(args.ckpt_name)

    for s in scenarios:
        todo = videos_for_scenario(videos, s, setup["videos"].get("degrade_split"))
        folder = "kp_smplestx" if not s["filters"] else f"kp_smplestx_{s['scenario']}"
        t0, n_done = time.time(), 0
        for i, v in enumerate(todo, 1):
            out = osp.join(repo, "keypoints", folder, v["sign"], osp.splitext(osp.basename(v["path"]))[0] + ".npz")
            if osp.exists(out):
                continue
            frames, fps = scenario_frames(v["path"], v["video"], setup["preprocess"], s)   # BGR, as for Sapiens/MediaPipe
            res = run_frames([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], fps, cfg, model, detector, args.batch)
            os.makedirs(osp.dirname(out), exist_ok=True)
            if "smplx_joint_proj" in res:
                np.savez_compressed(out, **convert(res))
            else:                                    # nobody found in any frame: empty keypoints, counts as unusable
                n = len(frames)
                np.savez_compressed(out, kp2d=np.full((n, 52, 2), np.nan, np.float32),
                                    kp3d=np.full((n, 52, 3), np.nan, np.float32), conf=np.zeros((n, 52), np.float32),
                                    joint_names=np.array(KEEP), frame=np.arange(n),
                                    image_hw=res["image_hw"], video_fps=res["video_fps"])
            n_done += 1
            eta = (time.time() - t0) / n_done * (len(todo) - i) / 60
            print(f"[{s['scenario']}] {i}/{len(todo)} {v['sign']}/{osp.basename(v['path'])}: "
                  f"{len(frames)} frames, det {res['detected'].mean():.0%}, ETA {eta:.0f} min", flush=True)
    print("done")


if __name__ == "__main__":
    main()
