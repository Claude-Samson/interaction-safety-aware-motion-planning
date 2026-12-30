# G0 CASE 3 原始 ISA-MPC 复现报告（Wave 2-B）

> 日期：2026-12-30  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 工作树：`/home/xfyai/workspace/projects/.worktrees/interaction-safety-aware-motion-planning/g0-case3`  
> 分支：`feat/g0-case3-repro`（基于 `feat/isa-mpc-original-reproduction @ 4f1d4e0`）  
> 原始算法基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`  
> 隔离环境：`/home/xfyai/miniforge3/envs/isa-mpc-py310`（Python 3.10.12）  
> 结论：**G0 CASE 3 复现通过；`Implementation/` 零修改；Run B 固定种子两次运行输出逐位一致；存在原始实现固有观察项，均只记录、未修改。**

---

## 1. 目标与范围

本任务只做 G0-4 CASE 3 的原始复现、无侵入日志/指标采集与中文报告撰写，覆盖：

- `Epsilon = [0.1, 0.4, 1]` 三组配置（对应 Notebook 中的 Small_Eps / Large_Eps / Determinini）；
- `Driver_Model.py` 人工驾驶变道（SV4，`k >= 11`）与 SV3 制动（`k >= 6`）；
- 99 次更新（100 帧）的完整原样运行；
- Run A（不设种子）与 Run B（固定种子 42，双次复跑）三轮独立运行；
- IPOPT 调用状态、分项耗时、11 个原始 `.npy` 基线对照；
- 3 段动画与 11 个 `.npy` 输出归档。

严格约束遵守情况：

- `Implementation/` 下任何 `.py`、`.ipynb`、`.mat`、`.npy` 均未修改；
- 每次运行前将 `Implementation/CASE_3_ISAMPC_SIM` 完整复制到 `reproduction/CASE_3/<run_id>/workdir/`，逐文件校验 SHA256 与原始文件一致后，再移除副本中的基线 `.npy`/`.mp4`，确保归档输出均由 Notebook 现场生成；
- 仅允许新增/修改：`reproduction/CASE_3/**`、`reproduction/scripts/run_case3_g0.py`、`reproduction/scripts/g0_case3_hook.py`、`reproduction/G0_CASE3_REPRODUCTION_REPORT.md`；
- 未执行 `git push`，未修改主分支，未提前修复任何原始算法疑似问题。

验收时：

- `git status --short Implementation/`：空；
- `git diff Implementation/`：空。

---

## 2. 环境与无侵入复现架构

### 2.1 环境

复用 G0-1 已验收隔离环境 `/home/xfyai/miniforge3/envs/isa-mpc-py310`，未新建虚拟环境、未重装依赖。关键版本：

| 组件 | 版本 |
|---|---:|
| Python | 3.10.12 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| matplotlib | 3.10.9 |
| casadi | 3.8.2 |
| scikit-image | 0.21.0 |
| nbclient | 0.11.0 |
| nbconvert | 7.17.2 |
| ipykernel | 7.3.0 |

环境快照见 `reproduction/CASE_3/environment.txt`（各 run 目录内另有一份副本）。

### 2.2 线性求解器兼容

原始代码在 4 处构造 IPOPT 求解器时写入 `"ipopt.linear_solver": "ma57"`（`Initialization_EV.contruct_MT_MPC`、`ISA_MPC.construct_QP`、`ISA_MPC.contruct_MT_MPC`、`IAIMM_KF.construct_QCQP`）。当前环境未安装 HSL/MA57（G0-1 已实测 `Invalid_Option`）。

运行时 hook 仅在 `casadi.Opti.solver` 层按 README 说明移除 `ipopt.linear_solver = "ma57"`，使用 IPOPT 3.14.19 默认 MUMPS 5.8.2；每次运行实际移除 4 次，算法代码零改动。

### 2.3 无侵入 hook 与 runner

- `reproduction/scripts/g0_case3_hook.py`：在 Kernel 启动后、Notebook Cell 0 前注入。
  - 捕获并记录初始 NumPy RNG 状态摘要（`rng_before`、`rng_after`）；Run B 在 Cell 0 前执行 `np.random.seed(42)`；
  - 将 `%matplotlib auto` 在 headless 环境映射为 `inline`，并设置 `MPLBACKEND=Agg`；
  - 包装 `casadi.Opti.solver` 与 `to_function`，记录每次 IPOPT 调用的 `step_k`、`source`、`epsilon`、`epsilon_index`、`return_status`、`success`、`iter_count`、`unified_return_status`、`wall_ms`、`error`；
  - 包装 `Priority_Sort.Sort`、`IAIMM_KF.Final_Return_Simulator`、`IAIMM_KF.Final_Return_Predictor`、`CAM.Final_Return`、`Driver_Model.Final_Return`、`ISA_MPC.Final_Return`，记录每步分项耗时与 CASE 3 特有触发事件；
  - 包装 `np.random.randint`，仅记录 Notebook Cell 12 中 SV4 控制增益抽样的随机索引与抽样后 RNG 状态；
  - 在仿真循环结束（代码单元 6）写出 `solver_status.csv`、`timing.csv`、`hook_meta.json`；在最后保存单元（代码单元 11）写出 `diagnostics_archive.pkl`。
- `reproduction/scripts/run_case3_g0.py`：负责工作副本复制与 SHA256 校验、Notebook 执行（`nbclient` cell timeout 1200 s）、输出归档、数值完整性检查、与原始 11 个 `.npy` 基线对照、PNG 图生成与中文 `summary.md` 撰写。

---

## 3. 原始参数与 CASE 3 特有机制

从原 Notebook 读取并确认：

| 参数 | 值 |
|---|---:|
| `Ts` | 0.32 s |
| `N` | 25 |
| `K_N` | 100 |
| 仿真循环 | `for k in range(1, K_N)`，共 99 次更新 |
| `N_Car` / `index_EV` | 6 / 5 |
| `N_Lane` / `N_M` / `N_M_EV` | 3 / 7 / 3 |
| `K_sampling` | 30 |
| `Epsilon` | `[0.1, 0.4, 1]` |
| `k_b`（SV3 制动触发） | 6 |
| `k_c`（SV4 人工驾驶变道触发） | 11 |
| EV 初速 | 95 km/h |
| SV3 减速度 `acc` | -1.2 m/s² |

原 Notebook 共 24 个单元（11 个代码单元），在隔离 `workdir/` 中全部无异常执行。

关于 `epsilon` 的表述：按路线图 §3.5，本报告不提前将 `epsilon` 解释为碰撞概率上界；在原始算法中，`epsilon` 是 `ISA_MPC.GMM_Model` 中 `skimage.measure.find_contours` 的占用等高线阈值参数（`epsilon == 1` 分支退化为确定性障碍边界）。

---

## 4. 三轮运行总览

| 运行 | run_id | 随机种子 | 24 单元无异常 | 99 步记录 | 11 个 `.npy` | 3 段动画 | 总墙钟耗时 |
|---|---|---:|---|---:|---|---|---:|
| Run A（作者原样） | `run_A_author_original` | 未设置 | 是 | 99/99 | 是 | 是 | 262.777 s |
| Run B-1（固定种子） | `run_B_seed42_r1` | 42 | 是 | 99/99 | 是 | 是 | 265.725 s |
| Run B-2（固定种子复跑） | `run_B_seed42_r2` | 42 | 是 | 99/99 | 是 | 是 | 267.129 s |

三轮共同完整性结果：

- `t.npy` 长度 100，范围 `0.0 .. 31.68 s`，步长 0.32 s；
- `State_EV_LOC_Small_Eps.npy`、`State_EV_LOC_Large_Eps.npy`、`State_EV_LOC_Determini.npy` 形状均为 `[8, 100]`；
- `State_SV4.npy` 形状为 `[6, 100]`；
- 11 个 `.npy` 全部有限，无 NaN/Inf；
- 诊断变量 `X_State` 长度 100，每步 6 辆车；`Control_EV` 长度 100，元素形状 `(3, 3, 25)`；
- 概率 `MU` 共检查 800 个概率向量：非负违规 0、归一化违规 0；
- 方差 `X_Var`/`Y_Var` 共检查 2164（Run A）/ 2166（Run B）个有效数组：非负违规 0；
- 占用 `OCC_SV` 共检查 1302（Run A）/ 1299（Run B）个有效数组：无效项 0；
- 3 段动画均生成：`Movie_1.mp4`、`Movie_2.mp4`、`Movie_3.mp4`。

---

## 5. CASE 3 特有验证

### 5.1 SV3 制动触发

- 触发阈值 `k_b = 6`；
- 三轮均记录到 94 次 `CAM.Final_Return` 调用，步号范围 `[6, 99]`，全部满足 `k >= 6` 且 `car_index == 3`；
- 对应 `CAM.Final_Return` 分项耗时真实非零（Run B-1 均值 0.081 ms）。

### 5.2 SV4 人工驾驶模型与随机控制增益

- 触发阈值 `k_c = 11`；
- 三轮均记录到 89 次 `Driver_Model.Final_Return` 调用，步号范围 `[11, 99]`，全部满足 `k >= 11`；
- Notebook 在每一步 `k >= 11` 对 `K_set_lon_driver` 抽取一次 `np.random.randint(0, len(K_set_lon_driver) - 1)`，三轮均记录到 89 次抽样，抽样步号与触发步号逐项一致；
- 每次抽样记录随机索引、抽样后 MT19937 状态摘要；同时记录 `Driver_Model.Final_Return` 实际使用的 `K_Lon` 与 `K_Lat`；
- `True_State_LC` 长度 101（初始状态 + 人工驾驶逐帧状态，含 `k == k_c - 1` 的预测追加，符合原始代码逻辑）。

抽样示例（Run A 前 3 步，仅作记录）：

| 步号 k | random_index | K_Lon | K_Lat |
|---:|---:|---|---|
| 11 | 9 | `[5.182758, 3.219552]` | `[0.198400, 1.120366, 1.705935]` |
| 12 | 324 | `[0.073531, 0.384569]` | `[0.240623, 1.247583, 1.779997]` |
| 13 | 466 | （完整值见 `diagnostics_archive.pkl`） | （完整值见 `diagnostics_archive.pkl`） |

抽样示例（Run B-1 前 2 步）：

| 步号 k | random_index | K_Lon | K_Lat |
|---:|---:|---|---|
| 11 | 723 | `[0.250816, 0.744660]` | `[0.206456, 1.215043, 1.736574]` |
| 12 | 310 | `[9.774e-06, 0.139418]` | `[0.215772, 0.862631, 1.559484]` |

### 5.3 RNG 状态摘要

| 运行 | `rng_before`（注入种子前） | `rng_after`（运行结束） |
|---|---|---|
| Run A | `MT19937 pos=623 sha256=80946d51…` | `MT19937 pos=394 sha256=be3bcf92…` |
| Run B-1 | `MT19937 pos=623 sha256=5bc80a6d…`（种子前熵） | `MT19937 pos=397 sha256=5343e324…` |
| Run B-2 | `MT19937 pos=623 sha256=2644c53d…`（种子前熵） | `MT19937 pos=397 sha256=5343e324…` |

说明：`rng_before` 在 `np.random.seed(42)` 之前捕获，反映进程启动时的 OS 熵，因此 B-1 与 B-2 不同属于预期；种子注入后的确定性由 `rng_after`、89 条抽样记录、89 条控制增益记录以及全部输出数组逐位一致共同证明。

---

## 6. IPOPT 求解状态统计

### 6.1 调用总数与状态分布

| 运行 | 总调用 | 成功 | 非成功 | 异常 |
|---|---:|---:|---:|---:|
| Run A | 1918 | 1866 | 52 | 0 |
| Run B-1 | 1880 | 1828 | 52 | 0 |
| Run B-2 | 1880 | 1828 | 52 | 0 |

三轮非成功状态全部为 `Infeasible_Problem_Detected`，全部来自 `IAIMM_KF.ProjectSpeed`；无异常抛出。

### 6.2 调用来源分布

| 来源 | Run A | Run B-1 | Run B-2 |
|---|---:|---:|---:|
| `Initialization_EV` | 1 | 1 | 1 |
| `IAIMM_KF.ProjectSpeed` | 977 | 978 | 978 |
| `ISA_MPC.ProjectSpeed` | 643 | 604 | 604 |
| `ISA_MPC.MT_MPC` | 297 | 297 | 297 |
| **合计** | **1918** | **1880** | **1880** |

Run B-1/B-2 按 `epsilon` 细分：

| 来源与 epsilon | 调用次数 | 状态 |
|---|---:|---|
| `ISA_MPC.ProjectSpeed@eps=0.1` | 198 | 全部 `Solve_Succeeded` |
| `ISA_MPC.MT_MPC@eps=0.1` | 99 | 全部 `Solve_Succeeded` |
| `ISA_MPC.ProjectSpeed@eps=0.4` | 198 | 全部 `Solve_Succeeded` |
| `ISA_MPC.MT_MPC@eps=0.4` | 99 | 全部 `Solve_Succeeded` |
| `ISA_MPC.ProjectSpeed@eps=1.0` | 208 | 全部 `Solve_Succeeded` |
| `ISA_MPC.MT_MPC@eps=1.0` | 99 | 全部 `Solve_Succeeded` |

Run A 按 `epsilon` 细分：`eps=0.1` 共 297 次、`eps=0.4` 共 334 次、`eps=1.0` 共 309 次，全部 `Solve_Succeeded`。Run A 与 Run B 的调用次数差异来自未固定种子时人工驾驶/估计不确定性抽样序列不同，导致 `ISA_MPC.ProjectSpeed` 与 `IAIMM_KF.ProjectSpeed` 的激活模式数量不同。

非成功调用步号：

- Run A（52 步）：`1–24, 41–48, 53–62, 76–85`；
- Run B-1/B-2（52 步，两者完全一致）：`1–24, 41–48, 51–60, 74–83`。

完整逐条记录见各 run 的 `solver_status.csv`。

---

## 7. 耗时统计

### 7.1 每步总耗时（99 步，ms）

| 运行 | 总耗时 | 均值 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Run A | 28542.671 | 288.310 | 285.257 | 325.776 | 351.522 | 381.032 |
| Run B-1 | 26637.744 | 269.068 | 269.829 | 288.563 | 294.919 | 295.005 |
| Run B-2 | 26706.935 | 269.767 | 269.767 | 287.950 | 308.451 | 324.585 |

说明：`total_step_ms` 仅统计 99 次仿真更新循环耗时；三轮总墙钟耗时约 263–267 s 的其余部分主要为 Cell 17/19/21 的 3 段动画渲染与编码。

### 7.2 分项耗时（Run B-1，ms）

| 分项 | 均值 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|
| `sort_ms`（`Priority_Sort`） | 0.145 | 0.143 | 0.158 | 0.195 | 0.201 |
| `imm_kf_final_ms`（`IAIMM_KF` 预测/模拟） | 58.693 | 57.382 | 66.466 | 74.185 | 77.830 |
| `ca_final_ms`（`CAM`，SV3） | 0.081 | 0.086 | 0.097 | 0.103 | 0.105 |
| `driver_final_ms`（`Driver_Model`，SV4） | 0.722 | 0.798 | 0.845 | 0.876 | 0.926 |
| `isa_mpc_final_ms`（三组 epsilon 合计） | 209.066 | 209.453 | 222.436 | 233.743 | 237.462 |
| `isa_mpc_eps0_final_ms`（epsilon=0.1） | 87.255 | 87.292 | 94.012 | 95.860 | 98.239 |
| `isa_mpc_eps1_final_ms`（epsilon=0.4） | 86.954 | 87.175 | 93.103 | 98.276 | 98.726 |
| `isa_mpc_eps2_final_ms`（epsilon=1.0） | 34.858 | 33.931 | 41.973 | 44.005 | 47.064 |
| `isa_mpc_project_solver_ms` | 19.163 | 18.512 | 24.068 | 25.047 | 26.026 |
| `isa_mpc_mt_solver_ms` | 74.118 | 73.095 | 79.644 | 84.885 | 92.013 |
| `imm_kf_project_solver_ms` | 31.072 | 30.034 | 37.039 | 46.040 | 50.176 |
| `isa_mpc_eps0_solver_ms` | 30.871 | 30.328 | 34.357 | 36.164 | 36.787 |
| `isa_mpc_eps1_solver_ms` | 31.132 | 30.540 | 34.109 | 37.041 | 41.965 |
| `isa_mpc_eps2_solver_ms` | 31.279 | 30.558 | 37.404 | 39.207 | 41.815 |

Run A 与 Run B-2 的完整分项统计见各自 `summary.md` 与 `timing.csv`。可观察到 `epsilon = 1` 分支由于跳过 GMM 等高线计算，其 `ISA_MPC` 耗时显著低于 `epsilon = 0.1/0.4`；GMM 计算时间包含在 `isa_mpc_final_ms` 中而不属于 IPOPT 求解耗时。

---

## 8. 与原始 11 个 `.npy` 基线对照

只读比对 `Implementation/CASE_3_ISAMPC_SIM/` 下原始 11 个 `.npy`（形状、NaN/Inf、MaxAbsDiff、RMSE、车道匹配率）。

### 8.1 Run A（未设种子）

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---:|---:|---:|
| `t.npy` | 是 | 0.0 | 0.0 | - |
| `State_EV_LOC_Small_Eps.npy` | 是 | 3.522825 | 0.527884 | - |
| `State_EV_LOC_Large_Eps.npy` | 是 | 29.771864 | 6.297246 | - |
| `State_EV_LOC_Determini.npy` | 是 | 2.963136 | 0.647427 | - |
| `Ref_Speed_EV_Small_Eps.npy` | 是 | 8.192568 | 1.902914 | - |
| `Ref_Speed_EV_Large_Eps.npy` | 是 | 8.550116 | 2.589842 | - |
| `Ref_Speed_EV_Determini.npy` | 是 | 6.944444 | 1.064341 | - |
| `Ref_Lane_EV_Small_Eps.npy` | 是 | 3.75 | 0.375000 | 0.99 |
| `Ref_Lane_EV_Large_Eps.npy` | 是 | 3.75 | 1.500000 | 0.84 |
| `Ref_Lane_EV_Determini.npy` | 是 | 3.75 | 0.992157 | 0.93 |
| `State_SV4.npy` | 是 | 3.428856 | 1.179283 | - |

### 8.2 Run B-1（固定种子 42；Run B-2 与之逐位一致）

| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---:|---:|---:|
| `t.npy` | 是 | 0.0 | 0.0 | - |
| `State_EV_LOC_Small_Eps.npy` | 是 | 4.155722 | 1.081474 | - |
| `State_EV_LOC_Large_Eps.npy` | 是 | 5.884598 | 1.373682 | - |
| `State_EV_LOC_Determini.npy` | 是 | 0.126611 | 0.036422 | - |
| `Ref_Speed_EV_Small_Eps.npy` | 是 | 8.192568 | 1.241259 | - |
| `Ref_Speed_EV_Large_Eps.npy` | 是 | 8.378664 | 1.167395 | - |
| `Ref_Speed_EV_Determini.npy` | 是 | 0.023651 | 0.004630 | - |
| `Ref_Lane_EV_Small_Eps.npy` | 是 | 0.0 | 0.0 | 1.00 |
| `Ref_Lane_EV_Large_Eps.npy` | 是 | 0.0 | 0.0 | 1.00 |
| `Ref_Lane_EV_Determini.npy` | 是 | 0.0 | 0.0 | 1.00 |
| `State_SV4.npy` | 是 | 0.877729 | 0.253610 | - |

对照结论：

- 11 个文件形状全部一致，无 NaN/Inf；
- `t.npy` 逐位一致；
- Run B-1 的 `Ref_Lane_EV_*` 三组车道参考与原始基线完全一致（匹配率 1.00），`Ref_Speed_EV_Determini` 与 `State_EV_LOC_Determini` 差异很小；
- 三组 `epsilon` 的 `Ref_Speed`/`State` 与 `State_SV4` 存在数值差异，符合原始 Notebook 中 `np.random.randint` 未固定种子（SV4 控制增益与 `IAIMM_KF.EstimateUncertainty` 采样）以及 G0 环境以默认 MUMPS 替代 MA57 的预期；Run B 固定种子后两次复跑逐位一致，说明差异并非运行不稳定造成；
- 未修改原始算法或原始 `.npy` 基线。

---

## 9. Run B-1 与 Run B-2 复现性诊断

对固定种子 42 的两次独立运行进行逐位比对（见 `reproduction/CASE_3/comparison_summary.json` 中 `run_B1_vs_B2`）：

| 检查项 | 结果 |
|---|---|
| 11 个 `.npy` SHA256 完全一致 | 是 |
| 11 个 `.npy` 数组逐元素完全一致 | 是 |
| 诊断数组（State_EV_LOC、Ref_Speed/Lane、State_SV4、True_State_LC、X_State_EV_* 等）完全一致 | 是 |
| `driver_draws`（89 条随机索引与抽样后 RNG 状态）一致 | 是 |
| `driver_triggers`（89 条 K_Lon/K_Lat）一致 | 是 |
| `cam_triggers`（94 条 SV3 触发）一致 | 是 |
| 运行结束 RNG 状态 `rng_after` 一致 | 是 |
| IPOPT 状态分布、来源分布、epsilon 分布、非成功步号一致 | 是 |
| 结论 `bitwise_equal` | **是（true）** |

说明：`rng_before` 为注入种子前的进程熵，两次不同属于预期，不纳入种子后确定性判据。

---

## 10. 原始实现观察项（只记录，未修改）

1. **MA57 配置**：原始 4 处 IPOPT 配置硬编码 `ipopt.linear_solver = "ma57"`；当前环境无 HSL/MA57，按 README 回退为默认 MUMPS。未修改源码。
2. **`IAIMM_KF.ProjectSpeed` 非成功状态**：三轮均出现 52 次 `Infeasible_Problem_Detected`，原始代码未检查求解状态，继续使用 IPOPT 返回的最后迭代值；无异常抛出。留待 G1 审查。
3. **SV4 随机增益抽样**：Notebook 中 `np.random.randint(0, len(K_set_lon_driver) - 1)` 上界为 `len - 1`，即不包含最后一个候选索引；`IAIMM_KF.EstimateUncertainty` 中多处采样同样使用 `len - 1` 上界。均为原始代码行为，未修改。
4. **`Driver_Model.VelocityTracking`**：函数内构造了 `stats.truncnorm` 分布对象 `x`、`y`，但未实际调用其 `rvs()` 采样；SV4 的随机性来自 Notebook 对控制增益的抽样。仅记录。
5. **`epsilon` 语义**：按路线图 §3.5，`epsilon` 在原始算法中是 GMM 占用等高线阈值参数，不应提前解释为碰撞概率上界。
6. **耗时差异**：`epsilon = 1` 分支在 `SafetyAwareOccupancy` 中直接使用确定性障碍边界，跳过 GMM 等高线计算，因此其单步 `ISA_MPC` 耗时明显低于 `epsilon = 0.1/0.4`。

---

## 11. 产物与验收

每个 run 目录（`reproduction/CASE_3/<run_id>/`）包含：

- `workdir/`：隔离工作副本（不含 `__pycache__`、`.ipynb_checkpoints`）；
- `executed_notebook.ipynb`：24 个单元全部无异常执行；
- `execution.log`、`source_hashes.txt`、`environment.txt`、`manifest.json`、`summary.md`；
- `solver_status.csv`：全部 1918（Run A）/ 1880（Run B）次 IPOPT 调用记录，含 `epsilon` 与 `epsilon_index`；
- `timing.csv`：99 步总步耗与 15 项分项耗时；
- `outputs/`：11 个 `.npy` 与 `diagnostics_archive.pkl`（含全部诊断变量、89 条人工驾驶抽样与触发记录、94 条 SV3 触发记录、RNG 状态摘要）；
- `figures/`：`Movie_1.mp4`、`Movie_2.mp4`、`Movie_3.mp4` 及 5 张 PNG（三组 epsilon 轨迹/参考速度/车道对比、耗时直方图、原始基线对比）。

汇总产物：

- `reproduction/CASE_3/comparison_summary.json`：三轮汇总指标、与原始 `.npy` 对照、B-1/B-2 逐位比对结果；
- `reproduction/CASE_3/.wave2_done.json`：Wave 2 完成标记（`status=completed`、`run_B1_vs_B2_bitwise_equal=true`、关键指标摘要）；
- `reproduction/G0_CASE3_REPRODUCTION_REPORT.md`：本报告。

验收核对：

| 验收项 | 结果 |
|---|---|
| `git status --short Implementation/` 为空 | 通过 |
| `git diff Implementation/` 为空 | 通过 |
| 三轮 `executed_notebook.ipynb` 24 单元无异常 | 通过 |
| 99 步均记录 | 通过 |
| 11 个 `.npy` 无 NaN/Inf | 通过 |
| `Movie_1/2/3.mp4` 均生成 | 通过 |
| Run B-1 与 Run B-2 输出逐位一致 | 通过 |
| `solver_status.csv`、`timing.csv` 聚合统计完整 | 通过 |
| 报告与各 run `summary.md` 为中文且内容完整 | 通过 |

---

## 12. 结论

G0 CASE 3 在零修改 `Implementation/` 的前提下完成三轮原始复现：24 单元无异常、99 步完整记录、11 个 `.npy` 全部有限、3 段动画正常生成；`Epsilon = [0.1, 0.4, 1]` 三组配置、SV3 制动（`k >= 6`）与 SV4 人工驾驶（`k >= 11`）触发均已验证并归档；Run B 固定种子 42 两次运行输出逐位一致；IPOPT 状态与分项耗时统计完整。原始实现观察项已记录，未做任何提前修复。
