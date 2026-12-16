# Experiment log

These local CPU measurements used the same recorded two-camera observations and fixed flow noise. They describe a small diagnostic, with no robot interaction. The input model was trained on LIBERO. The probe episodes were excluded from recovery training, but may have been seen in the original fine-tuning.

## 01 • Four selected projections

| Variant | First 10 RMSE | All 50 RMSE | Gripper disagreements / 80 | Demonstration MAE |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0.02414 |
| Binary initialisation | 0.11152 | 0.13621 | 1 | 0.02349 |
| After recovery | 0.06605 | 0.12751 | 0 | 0.02621 |

First-ten teacher disagreement fell by 40.8% after fitting. Demonstration error increased. Matching the teacher and matching a recorded demonstration are different objectives. The pilot included padding rows in the local training objective.

## 02 • Fifteen projections and numerical controls

| Variant | First 10 RMSE | All 50 RMSE | Gripper disagreements / 80 | Demonstration MAE |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0.02414 |
| Simulated INT8 | 0.00193 | 0.00211 | 0 | 0.02413 |
| Simulated INT4 | 0.03785 | 0.05956 | 0 | 0.02496 |
| Binary initialisation | 0.20344 | 0.49234 | 0 | 0.05258 |
| After recovery | 0.15656 | 0.27921 | 1 | 0.03179 |

First-ten teacher disagreement fell by 23.0% after recovery but remained about 4.1 times that of the simulated INT4 control. One gripper sign changed. This variant excludes padded tokens and uses more updates than the pilot. Comparing the two runs cannot isolate the effect of layer count.

RMSE pools normalised action differences over all samples, selected positions and seven coordinates. Gripper disagreement counts signs after unnormalisation over the first ten positions. Demonstration MAE is an unweighted mean of absolute errors across all seven raw coordinates and those first ten positions. The coordinates differ in scale. The 80 gripper positions come from eight chunks in four probe episodes and are correlated. They are not 80 independent trials.

Both runs used four tasks involving chocolate pudding, butter, cream cheese and alphabet soup. Two frames per episode were sampled. The initial and recovered variants were evaluated after packing and reloading. The first comparison observation was replayed after loading each consolidated mixed file, with zero maximum absolute difference from the stored recovered prediction in both checks.

## 03 • Next decision

All 200 observations across 50 different episodes were decoded successfully in the local data check. The notebook increases recovery steps and data coverage together. It evaluates feasibility at larger coverage. A separate matched-step study would be needed to attribute improvement to one change. Inspect per-task behaviour and gripper disagreements before expanding further. If drift remains large, investigate protecting the most sensitive layers or matching the action expert’s flow predictions directly.

## Receipts

Each folder includes the original run receipt, export receipt, sample manifest, training trace, paired predictions and recovered overlay. Base weights and raw demonstrations are downloaded from upstream. The recorded source hashes describe each execution. The second run added integer controls and padding exclusion after the pilot. The final release includes both configurations. Model updates are stored as data-only safetensors. The diagnostic predictions use probe order from samples.json.
