# G0 CASE 3 复现运行摘要：run_B_seed42_r2

- 运行 ID：`run_B_seed42_r2`
- 随机种子：`42`
- 开始时间：`2026-12-30T21:16:04+08:00`
- 结束时间：`2026-12-30T21:20:31+08:00`
- 运行总耗时：`267.129 s`
- 解释器：`3.10.12`
- 线性求解器：`mumps (ma57 option removed per README fallback; verified unavailable in G0-1)`
- MA57 配置移除次数：`4`

## 完整性检查

- 24 个 Notebook 单元全部无异常执行：`True`
- 时间数组 0..31.68 s、长度 100：`True`
- State_EV_LOC 三组形状：`100` 步；详见 `state_shapes`
  - `State_EV_LOC_Small_Eps.npy`：`[8, 100]`
  - `State_EV_LOC_Large_Eps.npy`：`[8, 100]`
  - `State_EV_LOC_Determini.npy`：`[8, 100]`
  - `Ref_Speed_EV_Small_Eps.npy`：`[100]`
  - `Ref_Speed_EV_Large_Eps.npy`：`[100]`
  - `Ref_Speed_EV_Determini.npy`：`[100]`
  - `Ref_Lane_EV_Small_Eps.npy`：`[100]`
  - `Ref_Lane_EV_Large_Eps.npy`：`[100]`
  - `Ref_Lane_EV_Determini.npy`：`[100]`
  - `State_SV4.npy`：`[6, 100]`
- 全部输出有限（无 NaN/Inf）：`True`
- 诊断变量 X_State 长度：`100`，每步车辆数：`[6]`
- Control_EV 长度：`100`，形状：`[(3, 3, 25)]`

## CASE 3 特有验证

- `Epsilon` 配置：`[0.1, 0.4, 1]`
- SV3 制动触发阈值 `k_b`：`6`；触发次数：`94`，步号范围：`[6, 99]`，全部满足 `k>=6` 且为 SV3：`True`
- SV4 人工驾驶触发阈值 `k_c`：`11`；触发次数：`89`，步号范围：`[11, 99]`，全部满足 `k>=11`：`True`
- SV4 控制增益随机抽样次数：`89`，步号与触发步一致：`True`
- 随机抽样前 5 条：`[{"k": 11, "random_index": 723, "rng_after": {"bit_generator": "MT19937", "pos": 591, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "90fcf263787e5554e8a44caa4bccb6262d2980a63735bbcfe92c24f3e70dc652"}}, {"k": 12, "random_index": 310, "rng_after": {"bit_generator": "MT19937", "pos": 360, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "33867e0cb20e3ea5b540eadfc34b6d89b3f7ec5780dfca74935d715f17659735"}}, {"k": 13, "random_index": 187, "rng_after": {"bit_generator": "MT19937", "pos": 113, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "42f4662bedf9a5a24af1b5b654dcd5895aea46a85c5407433ea6a15a4fa9ad50"}}, {"k": 14, "random_index": 570, "rng_after": {"bit_generator": "MT19937", "pos": 491, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "42f4662bedf9a5a24af1b5b654dcd5895aea46a85c5407433ea6a15a4fa9ad50"}}, {"k": 15, "random_index": 212, "rng_after": {"bit_generator": "MT19937", "pos": 243, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "c55ced80c2e9166ca036dedeba78ff2eb5ad8aff27c6558223b406a4d35a0288"}}]`
- 人工驾驶控制增益前 5 条：`[{"k": 11, "K_Lon": [0.250815978932722, 0.7446602270269544], "K_Lat": [0.20645576655032302, 1.2150425347186637, 1.7365736187616938], "rng_after": {"bit_generator": "MT19937", "pos": 591, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "90fcf263787e5554e8a44caa4bccb6262d2980a63735bbcfe92c24f3e70dc652"}}, {"k": 12, "K_Lon": [9.774389097722134e-06, 0.13941774415926694], "K_Lat": [0.21577154833352707, 0.862630932604382, 1.5594841960850852], "rng_after": {"bit_generator": "MT19937", "pos": 360, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "33867e0cb20e3ea5b540eadfc34b6d89b3f7ec5780dfca74935d715f17659735"}}, {"k": 13, "K_Lon": [0.04053282363095798, 0.28618941230394], "K_Lat": [0.3076309855799836, 1.262965800962775, 1.7649137185210404], "rng_after": {"bit_generator": "MT19937", "pos": 113, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "42f4662bedf9a5a24af1b5b654dcd5895aea46a85c5407433ea6a15a4fa9ad50"}}, {"k": 14, "K_Lon": [0.0958539903781453, 0.46019832565684715], "K_Lat": [0.2860840869115446, 1.3272258556764185, 1.801031535897904], "rng_after": {"bit_generator": "MT19937", "pos": 491, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "42f4662bedf9a5a24af1b5b654dcd5895aea46a85c5407433ea6a15a4fa9ad50"}}, {"k": 15, "K_Lon": [0.1308444274786291, 0.5302326269313998], "K_Lat": [0.46376184574414914, 1.464082099600261, 1.8623977765093047], "rng_after": {"bit_generator": "MT19937", "pos": 243, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "c55ced80c2e9166ca036dedeba78ff2eb5ad8aff27c6558223b406a4d35a0288"}}]`
- 初始 RNG 状态：`{"bit_generator": "MT19937", "pos": 623, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "2644c53db5c99373d6f971e0d9051e68ff363ae9c72275088d823c13daf35854"}`

## 数值检查

- MU 概率向量检查数：`800`，非负违规数：`0`，归一化违规数：`0`，None 计数：`0`
- 方差非负违规数：`0`，检查数组数：`2166`，None 计数：`5034`
- 占用 OCC_SV 无效项：`0`，检查数组数：`1299`，None 计数：`501`

## IPOPT 求解状态

- 总调用次数：`1880`，成功数：`1828`，非成功数：`52`，异常数：`0`
- 状态分布：`{"Solve_Succeeded": 1828, "Infeasible_Problem_Detected": 52}`
- 调用来源分布：`{"Initialization_EV": 1, "IAIMM_KF.ProjectSpeed": 978, "ISA_MPC.ProjectSpeed": 604, "ISA_MPC.MT_MPC": 297}`
- 调用来源与 epsilon 分布：`{"Initialization_EV": 1, "IAIMM_KF.ProjectSpeed": 978, "ISA_MPC.ProjectSpeed@eps=0.1": 198, "ISA_MPC.MT_MPC@eps=0.1": 99, "ISA_MPC.ProjectSpeed@eps=0.4": 198, "ISA_MPC.MT_MPC@eps=0.4": 99, "ISA_MPC.ProjectSpeed@eps=1.0": 208, "ISA_MPC.MT_MPC@eps=1.0": 99}`
- 各 epsilon 状态分布：`{"0.1": {"Solve_Succeeded": 297}, "0.4": {"Solve_Succeeded": 297}, "1.0": {"Solve_Succeeded": 307}}`
- 非成功调用来源分布：`{"IAIMM_KF.ProjectSpeed": 52}`
- 非成功调用步号：`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 41, 42, 43, 44, 45, 46, 47, 48, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83]`
- 失败调用（前 50 条）：`[{"call_index": "8", "step_k": "1", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "28", "step_k": "2", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "48", "step_k": "3", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "68", "step_k": "4", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "88", "step_k": "5", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "108", "step_k": "6", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "126", "step_k": "7", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "144", "step_k": "8", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "162", "step_k": "9", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "180", "step_k": "10", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "198", "step_k": "11", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "216", "step_k": "12", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "234", "step_k": "13", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "252", "step_k": "14", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "270", "step_k": "15", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "288", "step_k": "16", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "306", "step_k": "17", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "324", "step_k": "18", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "342", "step_k": "19", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "360", "step_k": "20", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "378", "step_k": "21", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "396", "step_k": "22", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "414", "step_k": "23", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "433", "step_k": "24", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "764", "step_k": "41", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "783", "step_k": "42", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "802", "step_k": "43", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "821", "step_k": "44", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "840", "step_k": "45", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "859", "step_k": "46", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "878", "step_k": "47", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "897", "step_k": "48", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "959", "step_k": "51", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "978", "step_k": "52", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "997", "step_k": "53", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1016", "step_k": "54", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1035", "step_k": "55", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1054", "step_k": "56", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1073", "step_k": "57", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1092", "step_k": "58", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1111", "step_k": "59", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1130", "step_k": "60", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1394", "step_k": "74", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1413", "step_k": "75", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1432", "step_k": "76", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1451", "step_k": "77", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1470", "step_k": "78", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1489", "step_k": "79", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1508", "step_k": "80", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1527", "step_k": "81", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}]`

## 每步耗时统计（ms）

| 指标 | 数值 |
|---|---:|
| 步数 | 99 |
| 总耗时 | 26706.935 |
| 均值 | 269.767 |
| P50 | 269.767 |
| P95 | 287.950 |
| P99 | 308.451 |
| Max | 324.585 |

分项耗时统计（ms，均值 / P50 / P95 / P99 / Max）：

| 分项 | 均值 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|
| sort_ms | 0.136 | 0.133 | 0.147 | 0.156 | 0.182 |
| imm_kf_final_ms | 58.498 | 57.129 | 65.511 | 73.626 | 79.117 |
| ca_final_ms | 0.080 | 0.085 | 0.091 | 0.097 | 0.101 |
| driver_final_ms | 0.730 | 0.805 | 0.858 | 0.921 | 0.961 |
| isa_mpc_final_ms | 209.963 | 209.979 | 224.346 | 247.578 | 257.642 |
| isa_mpc_eps0_final_ms | 87.333 | 87.154 | 94.987 | 97.185 | 123.379 |
| isa_mpc_eps1_final_ms | 87.233 | 87.045 | 94.044 | 102.970 | 104.687 |
| isa_mpc_eps2_final_ms | 35.397 | 34.337 | 42.277 | 46.057 | 47.148 |
| isa_mpc_project_solver_ms | 19.222 | 18.612 | 24.413 | 24.717 | 24.823 |
| isa_mpc_mt_solver_ms | 75.848 | 74.468 | 83.353 | 98.222 | 99.259 |
| imm_kf_project_solver_ms | 31.167 | 30.371 | 37.193 | 45.981 | 51.242 |
| isa_mpc_eps0_solver_ms | 31.420 | 30.786 | 35.565 | 38.754 | 49.093 |
| isa_mpc_eps1_solver_ms | 31.750 | 31.014 | 35.904 | 39.404 | 44.466 |
| isa_mpc_eps2_solver_ms | 31.900 | 31.007 | 37.859 | 41.825 | 42.645 |
| total_step_ms | 269.767 | 269.767 | 287.950 | 308.451 | 324.585 |

## 与原始 11 个 `.npy` 基线对照

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---:|---:|---:|
| t.npy | True | 0.0 | 0.0 | - |
| State_EV_LOC_Small_Eps.npy | True | 4.155721828901505 | 1.0814735127415371 | - |
| State_EV_LOC_Large_Eps.npy | True | 5.884597580547961 | 1.3736817284720888 | - |
| State_EV_LOC_Determini.npy | True | 0.12661126473585682 | 0.03642236703239028 | - |
| Ref_Speed_EV_Small_Eps.npy | True | 8.192568018360628 | 1.2412585566094854 | - |
| Ref_Speed_EV_Large_Eps.npy | True | 8.378663556430729 | 1.167394728033502 | - |
| Ref_Speed_EV_Determini.npy | True | 0.02365103308814298 | 0.004629570850502682 | - |
| Ref_Lane_EV_Small_Eps.npy | True | 0.0 | 0.0 | 1.0 |
| Ref_Lane_EV_Large_Eps.npy | True | 0.0 | 0.0 | 1.0 |
| Ref_Lane_EV_Determini.npy | True | 0.0 | 0.0 | 1.0 |
| State_SV4.npy | True | 0.8777293428613575 | 0.2536095027234996 | - |

## 产物

- `outputs/`：11 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）
- `figures/`：三组 `epsilon` 轨迹/参考速度/车道对比 PNG、耗时直方图、原始基线对比 PNG，以及 `Movie_1.mp4`、`Movie_2.mp4`、`Movie_3.mp4`（视频仅本地保存，未提交 Git）
- `solver_status.csv`、`timing.csv`、`manifest.json`

