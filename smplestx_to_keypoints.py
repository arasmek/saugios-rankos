"""
smplestx_to_keypoints.py - convert SMPLest-X .npz files (from batch_extract.py) into the
shared keypoint format used by sign_classifier.py.

For each video it writes one .npz with:
  kp2d        [T, J, 2]  image pixels (x right, y down), from SMPLest-X's 2D projection
  kp3d        [T, J, 3]  metres, root-relative (pelvis), camera axes (x right, y down, z forward)
  conf        [T, J]     1.0 where the person was detected, 0.0 otherwise
  joint_names [J]        names; L_/R_ prefixes are used for mirroring and normalization
  image_hw, video_fps

Joint set (J = 52): 12 upper-body/head + 20 left-hand + 20 right-hand points.

Usage (no GPU needed):
  python smplestx_to_keypoints.py --params_dir PARAMS --out_dir KP_SMPLESTX
"""
import argparse
import os
import os.path as osp

import numpy as np

# SMPLest-X 137-joint order: body 0-24, left hand 25-44, right hand 45-64, face 65-136
BODY_NAMES = ["Pelvis", "L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Ankle", "R_Ankle", "Neck",
              "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
              "L_Big_toe", "L_Small_toe", "L_Heel", "R_Big_toe", "R_Small_toe", "R_Heel",
              "L_Ear", "R_Ear", "L_Eye", "R_Eye", "Nose"]
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
HAND_NAMES = {s: [f"{s}_{f}_{i}" for f in FINGERS for i in range(1, 5)] for s in ("L", "R")}
ALL_NAMES = BODY_NAMES + HAND_NAMES["L"] + HAND_NAMES["R"]

KEEP_BODY = ["Neck", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
             "L_Ear", "R_Ear", "L_Eye", "R_Eye", "Nose"]
KEEP = KEEP_BODY + HAND_NAMES["L"] + HAND_NAMES["R"]
KEEP_IDX = [ALL_NAMES.index(n) for n in KEEP]

# SMPLest-X constants (configs: input_body_shape = (256, 192), output_hm_shape = (16, 16, 12)).
# smplx_joint_proj is in output-heatmap coordinates of the person crop.
HM_W, HM_H = 12.0, 16.0


def convert(d):
    n = len(d["frame"])
    det = d["detected"].astype(bool)
    bbox = d["bbox_xywh"]                                   # crop box in image pixels
    proj = d["smplx_joint_proj"][:, KEEP_IDX]               # [T, J, 2] heatmap coords
    kp2d = np.empty_like(proj)
    kp2d[..., 0] = proj[..., 0] / HM_W * bbox[:, None, 2] + bbox[:, None, 0]
    kp2d[..., 1] = proj[..., 1] / HM_H * bbox[:, None, 3] + bbox[:, None, 1]
    kp3d = d["smplx_joint_cam"][:, KEEP_IDX]
    conf = np.repeat(det[:, None].astype(np.float32), len(KEEP), 1)
    kp2d[~det] = np.nan
    kp3d[~det] = np.nan
    return {"kp2d": kp2d.astype(np.float32), "kp3d": kp3d.astype(np.float32), "conf": conf,
            "joint_names": np.array(KEEP), "frame": d["frame"],
            "image_hw": d["image_hw"] if "image_hw" in d else np.array([0, 0]),
            "video_fps": d["video_fps"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    n_ok = n_skip = 0
    for root, _, files in os.walk(args.params_dir):
        for fn in files:
            if not fn.endswith(".npz"):
                continue
            d = np.load(osp.join(root, fn))
            if "smplx_joint_proj" not in d.files:
                n_skip += 1
                continue
            out = osp.join(args.out_dir, osp.relpath(root, args.params_dir), fn)
            os.makedirs(osp.dirname(out), exist_ok=True)
            np.savez_compressed(out, **convert(d))
            n_ok += 1
    print(f"converted {n_ok} videos, skipped {n_skip} (no person detected) -> {args.out_dir}")


if __name__ == "__main__":
    main()
