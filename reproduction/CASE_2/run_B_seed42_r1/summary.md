# G0 CASE 2 复现运行摘要：run_B_seed42_r1

- 运行 ID：`run_B_seed42_r1`
- 随机种子：`42`
- 开始时间：`2026-12-30T21:03:33+08:00`
- 结束时间：`2026-12-30T21:05:29+08:00`
- 运行总耗时：`116.632 s`
- 解释器：`3.10.12`
- 线性求解器：`mumps (ma57 option removed per README fallback; verified unavailable in G0-1)`

## 完整性检查

- 19 个 Notebook 单元全部无异常执行：`True`
- 时间数组 0..31.68 s、长度 100：`True`
- State_EV_LOC 形状 `[8, 100]`，Ref_Speed_EV 形状 `[100]`，Ref_Lane_EV 形状 `[100]`
- 全部输出有限（无 NaN/Inf）：`True`
- 诊断变量 X_State 长度：`100`，每步车辆数：`[6]`
- Control_EV 长度：`100`，形状：`[(3, 25)]`
- Prio_List 长度：`100`，Ref_Speed_All 长度：`100`

## 数值检查

- MU 长度：`100`，非负违规数：`0`，归一化违规数：`0`，None 计数：`0`
- 占用 OCC_SV 无效项：`0`，None 计数：`170`，已检查数组数：`430`，形状：`[[4, 26]]`

## IPOPT 求解状态

- 总调用次数：`1262`，成功数：`1219`，非成功数：`43`，异常数：`0`
- 状态分布：`{"Solve_Succeeded": 1219, "Infeasible_Problem_Detected": 43}`
- 调用来源分布：`{"Initialization_EV": 1, "IAIMM_KF.ProjectSpeed": 964, "SC_MPC.ProjectSpeed": 198, "SC_MPC.MT_MPC": 99}`
- (source, return_status) 聚合：`{"Initialization_EV::Solve_Succeeded": 1, "IAIMM_KF.ProjectSpeed::Solve_Succeeded": 921, "IAIMM_KF.ProjectSpeed::Infeasible_Problem_Detected": 43, "SC_MPC.ProjectSpeed::Solve_Succeeded": 198, "SC_MPC.MT_MPC::Solve_Succeeded": 99}`
- 非成功调用来源分布：`{"IAIMM_KF.ProjectSpeed": 43}`
- 非成功调用步号：`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 49, 50, 51, 52, 53, 54, 55, 56, 57]`
- 失败调用（前 50 条）：`[{"call_index": "6", "step_k": "1", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "20", "step_k": "2", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "34", "step_k": "3", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "46", "step_k": "4", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "58", "step_k": "5", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "70", "step_k": "6", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "82", "step_k": "7", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "94", "step_k": "8", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "106", "step_k": "9", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "118", "step_k": "10", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "130", "step_k": "11", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "142", "step_k": "12", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "154", "step_k": "13", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "166", "step_k": "14", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "178", "step_k": "15", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "190", "step_k": "16", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "202", "step_k": "17", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "214", "step_k": "18", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "226", "step_k": "19", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "238", "step_k": "20", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "250", "step_k": "21", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "262", "step_k": "22", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "274", "step_k": "23", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "286", "step_k": "24", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "314", "step_k": "26", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "326", "step_k": "27", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "348", "step_k": "29", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "360", "step_k": "30", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "362", "step_k": "30", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "375", "step_k": "31", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "388", "step_k": "32", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "401", "step_k": "33", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "414", "step_k": "34", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "427", "step_k": "35", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "607", "step_k": "49", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "620", "step_k": "50", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "633", "step_k": "51", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "646", "step_k": "52", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "659", "step_k": "53", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "672", "step_k": "54", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "685", "step_k": "55", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "698", "step_k": "56", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "711", "step_k": "57", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}]`

## 每步耗时统计（ms）

| 指标 | 数值 |
|---|---:|
| 步数 | 99 |
| 总耗时 | 21290.586 |
| 均值 | 215.056 |
| P50 | 207.504 |
| P95 | 262.710 |
| P99 | 296.684 |
| Max | 352.159 |

### 分项耗时统计（ms，99 步聚合）

| 分项 | 均值 | P50 | P95 | P99 | Max | 总计 |
|---|---:|---:|---:|---:|---:|---:|
| sort_ms | 0.168 | 0.156 | 0.213 | 0.260 | 0.424 | 16.609 |
| imm_kf_final_ms | 52.311 | 49.506 | 69.046 | 105.151 | 123.766 | 5178.838 |
| ca_final_ms | 0.096 | 0.095 | 0.158 | 0.167 | 0.171 | 9.540 |
| sc_mpc_final_ms | 162.220 | 156.821 | 194.460 | 217.729 | 302.802 | 16059.795 |
| sc_mpc_occ_ms | 111.848 | 106.485 | 143.304 | 160.484 | 232.879 | 11072.986 |
| sc_mpc_project_solver_ms | 8.354 | 8.084 | 10.791 | 12.188 | 13.518 | 827.086 |
| sc_mpc_mt_solver_ms | 39.243 | 38.213 | 47.970 | 53.435 | 60.616 | 3885.051 |
| sc_mpc_opt_solver_ms | 47.597 | 46.609 | 59.132 | 65.629 | 70.395 | 4712.137 |
| imm_kf_project_solver_ms | 39.656 | 37.195 | 51.171 | 80.487 | 105.367 | 3925.941 |

## 与原始 `.npy` 基线对照

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---:|---:|---:|
| t.npy | True | 0.0 | 0.0 | - |
| State_EV_LOC.npy | True | 3.201411887684685 | 0.5794795349110511 | - |
| Ref_Speed_EV.npy | True | 11.31776439658866 | 2.121028947859969 | - |
| Ref_Lane_EV.npy | True | 0.0 | 0.0 | 1.0 |

## 产物

- `outputs/`：4 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）
- `figures/`：4 个诊断/对比 PNG 与 `Movie.mp4`（MP4 未提交 Git）
- `solver_status.csv`、`timing.csv`、`manifest.json`

