# G0 CASE 3 复现运行摘要：run_A_author_original

- 运行 ID：`run_A_author_original`
- 随机种子：`未设置（Run A 原样运行）`
- 开始时间：`2026-12-30T21:07:13+08:00`
- 结束时间：`2026-12-30T21:11:36+08:00`
- 运行总耗时：`262.777 s`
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
- 随机抽样前 5 条：`[{"k": 11, "random_index": 9, "rng_after": {"bit_generator": "MT19937", "pos": 12, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "c7ef1bb41025bdcce3d490ce97f226d230e6ee670e0a2846d313b32ef836fd96"}}, {"k": 12, "random_index": 324, "rng_after": {"bit_generator": "MT19937", "pos": 390, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "c7ef1bb41025bdcce3d490ce97f226d230e6ee670e0a2846d313b32ef836fd96"}}, {"k": 13, "random_index": 466, "rng_after": {"bit_generator": "MT19937", "pos": 150, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "3f0304494d698ab73cc9c503af0e4cbf5ffda9f29ad4a9178f71998e83d624d7"}}, {"k": 14, "random_index": 640, "rng_after": {"bit_generator": "MT19937", "pos": 510, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "3f0304494d698ab73cc9c503af0e4cbf5ffda9f29ad4a9178f71998e83d624d7"}}, {"k": 15, "random_index": 88, "rng_after": {"bit_generator": "MT19937", "pos": 243, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "dc3043e2b513aeb28a5147c51c4dc52f428000fd4b9f5b8c68c217f51ac61f83"}}]`
- 人工驾驶控制增益前 5 条：`[{"k": 11, "K_Lon": [5.182758182406013, 3.2195521994270457], "K_Lat": [0.19839978719107043, 1.120365912702283, 1.7059352378053303], "rng_after": {"bit_generator": "MT19937", "pos": 12, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "c7ef1bb41025bdcce3d490ce97f226d230e6ee670e0a2846d313b32ef836fd96"}}, {"k": 12, "K_Lon": [0.07353122333799199, 0.3845687765389945], "K_Lat": [0.24062273196053904, 1.2475827414475977, 1.7799967769326117], "rng_after": {"bit_generator": "MT19937", "pos": 390, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "c7ef1bb41025bdcce3d490ce97f226d230e6ee670e0a2846d313b32ef836fd96"}}, {"k": 13, "K_Lon": [0.009197015962362397, 0.28827474076988], "K_Lat": [0.2342227765208637, 1.254714806411363, 1.7628629767725523], "rng_after": {"bit_generator": "MT19937", "pos": 150, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "3f0304494d698ab73cc9c503af0e4cbf5ffda9f29ad4a9178f71998e83d624d7"}}, {"k": 14, "K_Lon": [0.05501240525837422, 0.3344436308643375], "K_Lat": [0.2958030879647642, 1.0088652731768264, 1.5393303208229476], "rng_after": {"bit_generator": "MT19937", "pos": 510, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "3f0304494d698ab73cc9c503af0e4cbf5ffda9f29ad4a9178f71998e83d624d7"}}, {"k": 15, "K_Lon": [1.41507925983241, 1.6823074985620896], "K_Lat": [0.2927385797827309, 1.0660165020687788, 1.6609725652718454], "rng_after": {"bit_generator": "MT19937", "pos": 243, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "dc3043e2b513aeb28a5147c51c4dc52f428000fd4b9f5b8c68c217f51ac61f83"}}]`
- 初始 RNG 状态：`{"bit_generator": "MT19937", "pos": 623, "has_gauss": 0, "cached_gaussian": 0.0, "state_sha256": "80946d51bedb16dc38bc5faac1c5405a0a67ff14fe8ed80ae8984999313664db"}`

## 数值检查

- MU 概率向量检查数：`800`，非负违规数：`0`，归一化违规数：`0`，None 计数：`0`
- 方差非负违规数：`0`，检查数组数：`2164`，None 计数：`5036`
- 占用 OCC_SV 无效项：`0`，检查数组数：`1302`，None 计数：`498`

## IPOPT 求解状态

- 总调用次数：`1918`，成功数：`1866`，非成功数：`52`，异常数：`0`
- 状态分布：`{"Solve_Succeeded": 1866, "Infeasible_Problem_Detected": 52}`
- 调用来源分布：`{"Initialization_EV": 1, "IAIMM_KF.ProjectSpeed": 977, "ISA_MPC.ProjectSpeed": 643, "ISA_MPC.MT_MPC": 297}`
- 调用来源与 epsilon 分布：`{"Initialization_EV": 1, "IAIMM_KF.ProjectSpeed": 977, "ISA_MPC.ProjectSpeed@eps=0.1": 198, "ISA_MPC.MT_MPC@eps=0.1": 99, "ISA_MPC.ProjectSpeed@eps=0.4": 235, "ISA_MPC.MT_MPC@eps=0.4": 99, "ISA_MPC.ProjectSpeed@eps=1.0": 210, "ISA_MPC.MT_MPC@eps=1.0": 99}`
- 各 epsilon 状态分布：`{"0.1": {"Solve_Succeeded": 297}, "0.4": {"Solve_Succeeded": 334}, "1.0": {"Solve_Succeeded": 309}}`
- 非成功调用来源分布：`{"IAIMM_KF.ProjectSpeed": 52}`
- 非成功调用步号：`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 41, 42, 43, 44, 45, 46, 47, 48, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85]`
- 失败调用（前 50 条）：`[{"call_index": "8", "step_k": "1", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "28", "step_k": "2", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "48", "step_k": "3", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "68", "step_k": "4", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "88", "step_k": "5", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "108", "step_k": "6", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "126", "step_k": "7", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "144", "step_k": "8", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "162", "step_k": "9", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "180", "step_k": "10", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "198", "step_k": "11", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "216", "step_k": "12", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "234", "step_k": "13", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "252", "step_k": "14", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "270", "step_k": "15", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "288", "step_k": "16", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "306", "step_k": "17", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "324", "step_k": "18", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "342", "step_k": "19", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "360", "step_k": "20", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "378", "step_k": "21", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "396", "step_k": "22", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "414", "step_k": "23", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "432", "step_k": "24", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "781", "step_k": "41", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "801", "step_k": "42", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "821", "step_k": "43", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "841", "step_k": "44", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "861", "step_k": "45", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "881", "step_k": "46", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "901", "step_k": "47", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "921", "step_k": "48", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1026", "step_k": "53", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1046", "step_k": "54", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1066", "step_k": "55", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1086", "step_k": "56", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1106", "step_k": "57", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1126", "step_k": "58", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1146", "step_k": "59", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1166", "step_k": "60", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1186", "step_k": "61", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1206", "step_k": "62", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1470", "step_k": "76", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1489", "step_k": "77", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1508", "step_k": "78", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1527", "step_k": "79", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1546", "step_k": "80", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1565", "step_k": "81", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1584", "step_k": "82", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "1603", "step_k": "83", "source": "IAIMM_KF.ProjectSpeed", "epsilon": "", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}]`

## 每步耗时统计（ms）

| 指标 | 数值 |
|---|---:|
| 步数 | 99 |
| 总耗时 | 28542.671 |
| 均值 | 288.310 |
| P50 | 285.257 |
| P95 | 325.776 |
| P99 | 351.522 |
| Max | 381.032 |

分项耗时统计（ms，均值 / P50 / P95 / P99 / Max）：

| 分项 | 均值 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|
| sort_ms | 0.141 | 0.138 | 0.160 | 0.183 | 0.186 |
| imm_kf_final_ms | 61.966 | 59.856 | 75.266 | 95.133 | 96.766 |
| ca_final_ms | 0.084 | 0.088 | 0.099 | 0.142 | 0.154 |
| driver_final_ms | 0.755 | 0.816 | 0.912 | 0.979 | 1.394 |
| isa_mpc_final_ms | 224.976 | 222.188 | 257.190 | 280.390 | 288.859 |
| isa_mpc_eps0_final_ms | 92.949 | 90.505 | 105.506 | 128.119 | 141.885 |
| isa_mpc_eps1_final_ms | 94.057 | 93.709 | 106.418 | 122.965 | 130.040 |
| isa_mpc_eps2_final_ms | 37.969 | 37.155 | 44.278 | 47.745 | 49.250 |
| isa_mpc_project_solver_ms | 21.380 | 20.110 | 29.368 | 30.648 | 31.447 |
| isa_mpc_mt_solver_ms | 83.317 | 81.682 | 94.832 | 111.842 | 132.982 |
| imm_kf_project_solver_ms | 33.045 | 32.104 | 41.238 | 48.991 | 68.954 |
| isa_mpc_eps0_solver_ms | 34.450 | 33.261 | 41.526 | 45.833 | 83.126 |
| isa_mpc_eps1_solver_ms | 35.937 | 35.335 | 43.878 | 46.701 | 56.124 |
| isa_mpc_eps2_solver_ms | 34.311 | 33.570 | 39.917 | 43.047 | 45.166 |
| total_step_ms | 288.310 | 285.257 | 325.776 | 351.522 | 381.032 |

## 与原始 11 个 `.npy` 基线对照

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---:|---:|---:|
| t.npy | True | 0.0 | 0.0 | - |
| State_EV_LOC_Small_Eps.npy | True | 3.522825162302638 | 0.5278837902752327 | - |
| State_EV_LOC_Large_Eps.npy | True | 29.771863973562745 | 6.297245768102969 | - |
| State_EV_LOC_Determini.npy | True | 2.9631358945302964 | 0.6474273337601874 | - |
| Ref_Speed_EV_Small_Eps.npy | True | 8.192568018214558 | 1.9029141651847918 | - |
| Ref_Speed_EV_Large_Eps.npy | True | 8.550115679074093 | 2.589841640738348 | - |
| Ref_Speed_EV_Determini.npy | True | 6.944444444250237 | 1.0643413580551726 | - |
| Ref_Lane_EV_Small_Eps.npy | True | 3.75 | 0.375 | 0.99 |
| Ref_Lane_EV_Large_Eps.npy | True | 3.75 | 1.5 | 0.84 |
| Ref_Lane_EV_Determini.npy | True | 3.75 | 0.9921567416492215 | 0.93 |
| State_SV4.npy | True | 3.4288556205382292 | 1.1792825503361588 | - |

## 产物

- `outputs/`：11 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）
- `figures/`：三组 `epsilon` 轨迹/参考速度/车道对比 PNG、耗时直方图、原始基线对比 PNG，以及 `Movie_1.mp4`、`Movie_2.mp4`、`Movie_3.mp4`（视频仅本地保存，未提交 Git）
- `solver_status.csv`、`timing.csv`、`manifest.json`

