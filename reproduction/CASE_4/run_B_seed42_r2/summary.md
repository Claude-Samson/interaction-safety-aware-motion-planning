# G0 CASE 4 复现运行摘要：run_B_seed42_r2

- 运行 ID：`run_B_seed42_r2`
- 随机种子：`42`
- 开始时间：`2026-12-30T21:04:52+08:00`
- 结束时间：`2026-12-30T21:05:37+08:00`
- 运行总耗时：`44.939 s`
- 解释器：`3.10.12`
- 线性求解器：`mumps (ma57 option removed per README fallback; IPOPT 3.14.19 default MUMPS 5.8.2)`

## 完整性检查

- 25 个 Notebook 单元全部无异常执行：`True`
- 时间数组 0..8.64 s、长度 28：`True`
- State_EV_LOC 形状 `[8, 28]`，State_SV 形状 `[7]`
- Ref_Speed_EV 形状 `[28]`，Ref_Lane_EV 形状 `[28]`
- 全部输出有限（无 NaN/Inf）：`True`
- `Movie.mp4` 生成：`True`（481989 bytes）
- 原始 `.py` / `.ipynb` 运行后 SHA256 未变：`True`

## 输入校验与时间对齐

- 7 个 HighD 输入文件全部存在、可读、长度 28：`True`
  - `ID452.npy`：长度/有限 `True/True`，SHA256 `42a563ad06332c9da930cdbfca6f2f3c21a154ce15de66e90fdd914347694651`
  - `ID454.npy`：长度/有限 `True/True`，SHA256 `bd6be5dcc07818ab308e6189e22a64b3ecc2be64d5b81a99dbd4d0cae296ac06`
  - `ID455.npy`：长度/有限 `True/True`，SHA256 `dc7af3d0ef0fd15ed8c5c7f5bca88c1137ffb6825652ccc74d7a1f57c48eea6b`
  - `ID456.npy`：长度/有限 `True/True`，SHA256 `2cf28626e7cd67b53c3da80e525ecc05c5d414521e6775d049e1df117d656aef`
  - `ID457.npy`：长度/有限 `True/True`，SHA256 `3e4224d8a209bb658510a5be4bf9224e06746372846d433dec99d3e2e9ce46b4`
  - `ID458.npy`：长度/有限 `True/True`，SHA256 `71f9c5ca226318f9d5bdc27ef4fce5a56a16aaa65d5e6a95b64d24cf082c5a4c`
  - `ID459.npy`：长度/有限 `True/True`，SHA256 `0182f40becb755eeb5f7da9b323c8c167812b9a3da82bae7bd13e2e3cfee11dc`
- 真实轨迹 V0..V6 长度 28：`True`
- 加噪观测 Y 长度 `28`，每步条目数 `[8]`，全部为 3 维：`True`（Cell 16/18 原地追加虚拟 EV 观测，每步共 8 项）
- 观测噪声协方差 R：`[[1e-05, 0.0, 0.0], [0.0, 1e-05, 0.0], [0.0, 0.0, 1e-05]]`，diag=1e-5：`True`
- 观测噪声残差（k=1..27）：`{"n": 567, "max_abs": 0.008993351318729026, "std": 0.0032064678875408413, "mean": -1.4533015247856177e-06}`
- 预测轨迹 X_Pre 长度 `28`，形状 `[[6, 26]]`，对齐：`True`
- 预测轨迹 X_Pre_EV 长度 `28`，形状 `[[6, 26]]`，对齐：`True`
- 虚拟自车本地状态列表 X_State_EV_LOC 长度 `29`（含 29 项，输出取前 28 列），与 State_EV_LOC 一致：`True`
- 实验参数：`{"K_N": 28, "Ts": 0.32, "N": 25, "N_Car": 8, "epsilon": 0.1, "index_EV": 7}`，校验通过：`True`
- 时间对齐总判定：`True`
- 初始 RNG 状态摘要：`{"bit_generator": "MT19937", "pos": 623, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "e93327abb18c9d81af6beaaf75acf8718cdc2262793bab3cf46263ed2d36eb82"}`
- 结束 RNG 状态摘要：`{"bit_generator": "MT19937", "pos": 293, "has_gauss": 1, "cached_gaussian": -1.0730552296239266, "state_sha256": "81e4a510fb5de44b6d2236fbbac7fc64752d06577c53408cd82bd51d69a270f8"}`

## IPOPT 求解状态（按 phase / source / return_status 聚合）

- 总调用次数：`536`，成功数：`522`，非成功数：`14`，异常数：`0`
- 按阶段调用次数：`{"prediction_6_1": 454, "init_6_2": 1, "mpc_6_2": 81}`
- 按来源调用次数：`{"IAIMM_KF.ProjectSpeed": 454, "Initialization_EV": 1, "ISA_MPC.ProjectSpeed": 54, "ISA_MPC.MT_MPC": 27}`
- 按状态分布：`{"Solve_Succeeded": 522, "Infeasible_Problem_Detected": 14}`

| phase | source | return_status | 次数 |
|---|---|---|---:|
| init_6_2 | Initialization_EV | Solve_Succeeded | 1 |
| mpc_6_2 | ISA_MPC.MT_MPC | Solve_Succeeded | 27 |
| mpc_6_2 | ISA_MPC.ProjectSpeed | Solve_Succeeded | 54 |
| prediction_6_1 | IAIMM_KF.ProjectSpeed | Infeasible_Problem_Detected | 14 |
| prediction_6_1 | IAIMM_KF.ProjectSpeed | Solve_Succeeded | 440 |

- 非成功调用（前 100 条）：`[{"call_index": "13", "phase": "prediction_6_1", "step_k": "1", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "49", "phase": "prediction_6_1", "step_k": "3", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "85", "phase": "prediction_6_1", "step_k": "5", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "103", "phase": "prediction_6_1", "step_k": "6", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "137", "phase": "prediction_6_1", "step_k": "8", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "356", "phase": "prediction_6_1", "step_k": "21", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "372", "phase": "prediction_6_1", "step_k": "22", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "388", "phase": "prediction_6_1", "step_k": "23", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "404", "phase": "prediction_6_1", "step_k": "24", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "420", "phase": "prediction_6_1", "step_k": "25", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "431", "phase": "prediction_6_1", "step_k": "26", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "436", "phase": "prediction_6_1", "step_k": "26", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "447", "phase": "prediction_6_1", "step_k": "27", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "452", "phase": "prediction_6_1", "step_k": "27", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}]`

## 两阶段每步耗时统计（ms）

| phase | 步数 | 总耗时 | 均值 | P50 | P95 | P99 | Max | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prediction_6_1 | 27 | 4211.158 | 155.969 | 148.087 | 201.699 | 212.619 | 214.650 | 129.196 |
| mpc_6_2 | 27 | 2820.562 | 104.465 | 94.656 | 150.411 | 156.138 | 157.549 | 79.195 |

- 两阶段各 27 步均记录：`True`

## 与原始 `.npy` 基线对照

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道/帧匹配率 |
|---|---|---:|---:|---:|
| t.npy | True | 0.0 | 0.0 | - |
| State_EV_LOC.npy | True | 0.11022791780999341 | 0.0181630064290596 | - |
| Ref_Speed_EV.npy | True | 0.5030005744425772 | 0.11844862160735617 | - |
| Ref_Lane_EV.npy | True | 0.0 | 0.0 | 1.0 |
| State_SV.npy | True | 0.0 | 0.0 | 1.0 |

## 产物

- `outputs/`：5 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）
- `figures/`：对齐图、参考速度/车道对照图、两阶段耗时直方图、原始基线对照图与 `Movie.mp4`（未提交 Git）
- `solver_status.csv`、`timing.csv`、`manifest.json`、`executed_notebook.ipynb`、`execution.log`

> 说明：HighD 数据仅用于原始方法在真实交通轨迹上的离线预测与规划验证，不代表半挂卡车实车验证。

