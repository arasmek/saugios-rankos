# saugios-rankos

Comparing pose estimators (SMPLest-X, Sapiens, MediaPipe) as input to one shared isolated ASL sign classifier: 44 signs, 1,348 videos, participant-independent train/val/test split.

## Workflow

```
videos ──► pose estimator ──► keypoints/kp_<model>/            (clean, all 1,348 videos)
       └─► degradations.py ──► keypoints/kp_<model>_<scenario>/ (degraded, 535 test-split videos)
                                         │
                              sign_classifier.py (same transformer, settings, seeds for every model)
                                         ▼
                 results/model_comparison/<model>/  (clean + degraded test accuracy)
```

One uniform process for every pose model:

1. **Same videos and frames.** `eval_setup.txt` (which videos, preprocessing, tests, seeds, classifier settings), `tests.txt` (the degradations) and `degradations.py` (the code that makes the frames) are shared by all pose pipelines.
2. **Same keypoint format.** One `.npz` per video, the same 52 joints and names (neck, shoulders, elbows, wrists, ears, eyes, nose, 20 points per hand). Clean videos go to `kp_<model>/`, degraded ones to `kp_<model>_<scenario>/`.
3. **Same classifier and split.** `sign_classifier.py`: a small transformer on keypoint positions, official signer-independent split from `all_videos.txt` (train 646 / val 167 / test 535 videos; test signers never seen in training), `MIN_CONF = 0` (like-for-like: SMPLest-X confidence is only 0/1), 3 seeds.
4. **Train on clean, test on degraded.** For each pose model, the classifier is trained once on its clean keypoints and tested unchanged on the test videos of every degraded scenario. A test video with no usable keypoints (no shoulders found) counts as wrong. One classifier per model, so a model's numbers don't depend on which other models are compared.

## How to run (every model the same way)

Settings for everyone are in `eval_setup.txt` (all 1,348 videos at original resolution; degraded scenarios on the 535 test videos; tests `resolution`, `fps`, `compression`, `codec`). Don't change it for one model only. Videos are 640x480 (96%) or 960x540, so the resolution test starts at 360.

**1. Keypoints, per pose model** (the clean ones first, then the degraded ones; finished videos are skipped, so every step can be stopped and restarted):

| Model | Run | Writes |
|---|---|---|
| MediaPipe | `mediapipe_classifier.ipynb` (Run All), then `mediapipe_to_keypoints.ipynb` | `kp_mediapipe/` + `kp_mediapipe_<scenario>/` |
| Sapiens | `sapiens_pipeline.ipynb` (runs `sapiens_to_keypoints.ipynb` at its end) | `kp_sapiens/` + `kp_sapiens_<scenario>/` |
| SMPLest-X | on the GPU machine, from the SMPLest-X repo: `PYTHONPATH=$(pwd):/path/to/saugios-rankos python /path/to/saugios-rankos/smplestx_extract.py --repo /path/to/saugios-rankos --gpu 0` | `kp_smplestx_<scenario>/` (`kp_smplestx/` is already in git) |

Before a full MediaPipe run, delete the old `keypoints/kp_mediapipe*` folders and `results/model_comparison/mediapipe/`: they hold only 3 signs from an early test, and that classifier would otherwise be reused.
Sapiens: `kp_sapiens/` in git was made with the first detected box; the pipeline now uses the largest box (like SMPLest-X), so rerun it for clean and degraded keypoints that match.

**2. Classifier and comparison:** `model_comparison.ipynb`, Run All. Its first table shows the keypoint files per model and scenario: the `original` row must say **1348** for every model, each degraded row **535** (0 = that scenario is skipped for that model). The first time, it trains one classifier per model on its clean keypoints (3 seeds, a few minutes on a GPU) and saves it; later runs load that frozen classifier and only test it, so new degraded tests can be added without changing earlier results (`RETRAIN = True` only when a model's clean keypoints change). Results: `results/model_comparison/` (`classifier_summary.csv`, `classifier_thresholds.csv`, `classifier_accuracy.png`, one folder per model).

**3. Commit:** the `keypoints/kp_<model>*` folders and `results/`, including the frozen classifiers `results/model_comparison/<model>/model_seed*.pt` (about 15 MB per model), so everyone tests the same classifier. Other `*.pt` files are ignored. Clear notebook outputs before committing.

## Files

| File | What it does |
|---|---|
| `eval_setup.txt` | Shared settings: videos (all, original resolution), `degrade_split` (`test`), tests to run, random seeds, classifier settings. |
| `tests.txt`, `degradations.py` | Degradation definitions and the shared code that reads videos, degrades frames and selects videos. |
| `sign_classifier.py` | **The classifier.** Train on one keypoint folder; `--test_dirs` tests the trained models on other folders. |
| `sign_eval.py` | Runs `sign_classifier.py` once per pose model over all scenarios and collects the results. |
| `model_comparison.ipynb` | **Main comparison.** Clean accuracy per model, accuracy vs degradation level, where each model drops below 90% of its clean accuracy. |
| `sign_classifier.ipynb` | One classifier run on one keypoint folder (for single experiments, e.g. 2D vs 3D). |
| `smplestx_extract.py` | SMPLest-X on the degraded scenarios (run on the GPU machine from the SMPLest-X repo) → `kp_smplestx_<scenario>/`. |
| `smplestx_to_keypoints.py` | Raw SMPLest-X output (`batch_extract.py`) → `kp_smplestx/`. |
| `sapiens_pipeline.ipynb`, `sapiens_to_keypoints.ipynb` | Sapiens-1B with the same person detector as SMPLest-X (YOLOv8x, largest box) → `kp_sapiens[_<scenario>]/`. |
| `mediapipe_classifier.ipynb`, `mediapipe_to_keypoints.ipynb` | MediaPipe keypoints and keypoint-quality metrics → `kp_mediapipe[_<scenario>]/`. |

## Folders

| Folder | Content | In git |
|---|---|---|
| `dataset/` | videos and `video_info/all_videos.txt` (labels + split) | yes (check the ASL Citizen licence before making the repo public) |
| `keypoints/kp_<model>[_<scenario>]/` | shared keypoint format, one `.npz` per video | yes |
| `results/<run>/` | classifier results (`results.json`, `per_sign_test.csv`, `degraded.csv`, ...) | yes |
| `sapiens/`, `sapiens_results/` | Sapiens code and raw output | no |
| `data/`, `cache/` | MediaPipe data and cache | no |

## Results so far (clean test top-1, 3 seeds, from `sign_classifier.ipynb`)

| Run | Test top-1 |
|---|---|
| SMPLest-X 2D | 0.629 ± 0.017 |
| SMPLest-X 3D | 0.637 ± 0.022 |
| Sapiens 2D (`MIN_CONF = 0`, like-for-like) | 0.670 ± 0.004 |

`MIN_CONF = 0` is the like-for-like setting: SMPLest-X confidence is only 0 or 1, so the 0.3 filter removes nothing there but about half of the Sapiens keypoints. See the Sapiens appendix of `sign_classifier.ipynb`. `MIN_CONF = 0` is now the default everywhere.

The Sapiens keypoints above were made with the first detected box; `sapiens_pipeline.ipynb` now uses the largest box, like SMPLest-X. Regenerating `kp_sapiens` with the current pipeline keeps clean and degraded Sapiens keypoints consistent.
