# G0 CASE 1 复现运行摘要：run_A_author_original

- 运行 ID：`run_A_author_original`
- 随机种子：`未设置（Run A 原样运行）`
- 开始时间：`2026-12-30T20:47:03+08:00`
- 结束时间：`2026-12-30T20:49:10+08:00`
- 运行总耗时：`127.692 s`
- 解释器：`3.10.12`
- 线性求解器：`mumps (ma57 option removed per README fallback; verified unavailable in G0-1)`

## 完整性检查

- 19 个 Notebook 单元全部无异常执行：`True`
- 时间数组 0..31.68 s、长度 100：`True`
- State_EV_LOC 形状 `[8, 100]`，State_SV4 形状 `[6, 100]`
- 全部输出有限（无 NaN/Inf）：`True`
- 诊断变量 X_State 长度：`100`，每步车辆数：`[6]`
- Control_EV 长度：`100`，形状：`[(3, 25)]`

## 数值检查

- MU 长度：`100`，非负违规数：`0`，归一化违规数：`0`，None 计数：`0`
- 方差非负违规数：`0`，None 计数：`5056`
- 占用 OCC_SV 无效项：`0`，None 计数：`174`

## IPOPT 求解状态

- 总调用次数：`1265`，成功数：`1222`，非成功数：`43`，异常数：`0`
- 状态分布：`{"Solve_Succeeded": 1222, "Infeasible_Problem_Detected": 43}`
- 调用来源分布：`{"Initialization_EV": 1, "IAIMM_KF.ProjectSpeed": 964, "ISA_MPC.ProjectSpeed": 201, "ISA_MPC.MT_MPC": 99}`
- 非成功调用来源分布：`{"IAIMM_KF.ProjectSpeed": 43}`
- 非成功调用步号：`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 49, 50, 51, 52, 53, 54, 55, 56, 57]`
- 失败调用（前 50 条）：`[{"call_index": "6", "step_k": "1", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "20", "step_k": "2", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "34", "step_k": "3", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "46", "step_k": "4", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "58", "step_k": "5", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "70", "step_k": "6", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "82", "step_k": "7", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "94", "step_k": "8", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "106", "step_k": "9", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "118", "step_k": "10", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "130", "step_k": "11", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "142", "step_k": "12", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "154", "step_k": "13", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "166", "step_k": "14", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "178", "step_k": "15", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "190", "step_k": "16", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "202", "step_k": "17", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "214", "step_k": "18", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "226", "step_k": "19", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "238", "step_k": "20", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "250", "step_k": "21", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "262", "step_k": "22", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "274", "step_k": "23", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "286", "step_k": "24", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "315", "step_k": "26", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "328", "step_k": "27", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "351", "step_k": "29", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "363", "step_k": "30", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "365", "step_k": "30", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "378", "step_k": "31", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "391", "step_k": "32", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "404", "step_k": "33", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "417", "step_k": "34", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "430", "step_k": "35", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "610", "step_k": "49", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "623", "step_k": "50", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "636", "step_k": "51", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "649", "step_k": "52", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "662", "step_k": "53", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "675", "step_k": "54", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "688", "step_k": "55", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "701", "step_k": "56", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}, {"call_index": "714", "step_k": "57", "source": "IAIMM_KF.ProjectSpeed", "return_status": "Infeasible_Problem_Detected", "success": "False", "error": ""}]`

## 每步耗时统计（ms）

| 指标 | 数值 |
|---|---:|
| 步数 | 99 |
| 总耗时 | 20735.836 |
| 均值 | 209.453 |
| P50 | 191.738 |
| P95 | 278.983 |
| P99 | 284.422 |
| Max | 291.772 |

## 与原始 `.npy` 基线对照

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---:|---:|---:|
| t.npy | True | 0.0 | 0.0 | - |
| State_EV_LOC.npy | True | 0.04119249251971269 | 0.007514080022294015 | - |
| Ref_Speed_EV.npy | True | 0.12231356859095044 | 0.02470765734071765 | - |
| Ref_Lane_EV.npy | True | 0.0 | 0.0 | 1.0 |
| Ref_Speed_SV4.npy | True | 3.197442310920451e-14 | 7.460698725481052e-15 | - |
| Ref_Lane_SV4.npy | True | 0.0 | 0.0 | 1.0 |
| State_SV4.npy | True | 3.410605131648481e-13 | 7.693076852003793e-14 | - |

## 产物

- `outputs/`：7 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）
- `figures/`：诊断与对比 PNG（`Movie.mp4` 仅本地保存，未提交 Git）
- `solver_status.csv`、`timing.csv`、`manifest.json`

