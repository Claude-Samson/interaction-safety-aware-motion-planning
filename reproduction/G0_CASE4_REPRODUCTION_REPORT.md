# G0 CASE 4（HighD 真实交通轨迹离线预测与规划）原始复现报告

> 日期：2026-12-30  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 工作树：`/home/xfyai/workspace/projects/.worktrees/interaction-safety-aware-motion-planning/g0-case4`  
> 分支：`feat/g0-case4-repro`  
> HEAD：`4f1d4e0bdd6cb5215a209f3eddd6b20cecec0d4d`  
> 原始算法基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`  
> 结论：**G0 CASE 4 原始复现通过（存在原始实现观察项，均只记录、未修改）**

> 范围声明：HighD 数据仅用于原始方法在真实交通轨迹上的离线预测与规划验证，**不代表半挂卡车实车验证**。本任务未修改 `Implementation/` 下任何源码、Notebook、输入轨迹或 `.npy` 基线，未修改任何算法逻辑。

---

## 1. 任务范围与隔离措施

- 仅在允许范围内新增文件：
  - `reproduction/scripts/run_case4_g0.py`
  - `reproduction/scripts/g0_case4_hook.py`
  - `reproduction/CASE_4/**`
  - `reproduction/G0_CASE4_REPRODUCTION_REPORT.md`
- 未修改 `Implementation/`、`reproduction/CASE_1/**`、`reproduction/CASE_2/**`、`reproduction/CASE_3/**`、`reproduction/.gitignore`、`reproduction/G0_baseline_source_hashes.txt` 及已有脚本。
- 每次运行都将 `Implementation/CASE_4_ISAMPC_HDDATA_SIM` 完整复制到 `reproduction/CASE_4/<run_id>/workdir/`（仅排除 `__pycache__` 与 `.ipynb_checkpoints`），复制后逐文件校验 SHA256 与源目录一致；随后从隔离副本中移除旧的 `Movie.mp4` 与 5 个旧 `.npy`，确保产物为本次运行新生成。
- 运行时仅在 `casadi.Opti.solver` 层按 README 说明移除 `"ipopt.linear_solver": "ma57"`，使用 IPOPT 3.14.19 默认线性求解器 MUMPS 5.8.2；未修改任何算法代码、模型或 Notebook。
- 三轮运行结束后，`workdir/` 内所有 `.py` / `.ipynb` 的 SHA256 与源目录保持一致（`workdir_code_unchanged=True`）。
- 验收时 `git status --short Implementation/` 为空，`git diff Implementation/` 为空。

---

## 2. 环境与输入校验

### 2.1 环境

- 复用已验收 Python 3.10.12 隔离环境：`/home/xfyai/miniforge3/envs/isa-mpc-py310`
- 关键组件：Python 3.10.12、numpy 1.26.4、scipy 1.15.3、matplotlib 3.10.9、casadi 3.8.2、scikit-image 0.21.0、nbclient 0.11.0、nbformat 5.11.1、ipykernel 7.3.0、ffmpeg `/usr/bin/ffmpeg`
- 线性求解器：IPOPT 3.14.19 默认 MUMPS 5.8.2（运行时移除 ma57 选项）
- 环境快照见 `reproduction/CASE_4/environment.txt`。

### 2.2 7 个 HighD 输入轨迹文件

7 个输入文件均存在、可读、长度 28、数值有限；字段结构一致：`frames, x, y, vx, vy, ax, ay, traveledDistance`。所有车辆 `frames` 范围均为 `10527..10743`，严格递增。

| 文件 | 对应变量 | SHA256 | 长度/有限 |
|---|---|---|---:|
| `ID452.npy` | `V0` | `42a563ad06332c9da930cdbfca6f2f3c21a154ce15de66e90fdd914347694651` | True / True |
| `ID454.npy` | `V1` | `bd6be5dcc07818ab308e6189e22a64b3ecc2be64d5b81a99dbd4d0cae296ac06` | True / True |
| `ID455.npy` | `V2` | `dc7af3d0ef0fd15ed8c5c7f5bca88c1137ffb6825652ccc74d7a1f57c48eea6b` | True / True |
| `ID456.npy` | `V3` | `2cf28626e7cd67b53c3da80e525ecc05c5d414521e6775d049e1df117d656aef` | True / True |
| `ID457.npy` | `V4` | `3e4224d8a209bb658510a5be4bf9224e06746372846d433dec99d3e2e9ce46b4` | True / True |
| `ID458.npy` | `V5` | `71f9c5ca226318f9d5bdc27ef4fce5a56a16aaa65d5e6a95b64d24cf082c5a4c` | True / True |
| `ID459.npy` | `V6` | `0182f40becb755eeb5f7da9b323c8c167812b9a3da82bae7bd13e2e3cfee11dc` | True / True |

完整输入校验记录见 `reproduction/CASE_4/input_validation.json`。

---

## 3. 复现方法与采集设计

### 3.1 无侵入运行时 Hook（`reproduction/scripts/g0_case4_hook.py`）

- 在 Notebook 首个单元执行前注入，不修改任何原始 `.py` / `.ipynb`。
- 通过 IPython `pre_run_cell` / `post_run_cell` 识别当前单元阶段：
  - **6.1 IAIMM-KF 预测段（Cell 13）**：`phase = prediction_6_1`
  - **6.2 MPC 初始化（Cell 16）**：`phase = init_6_2`
  - **6.2 MPC 规划段（Cell 18）**：`phase = mpc_6_2`
- 在 `casadi.Opti.solver` 层移除 `ma57` 选项；在 `casadi.Opti.to_function` 返回的 callable 外层计时并采集 `fn.stats()`，记录 `phase`、`step_k`、调用来源、求解状态、迭代次数、耗时与异常。
- 通过包装 `Priority_Sort.Sort`、`IAIMM_KF.Final_Return`、`ISA_MPC.Final_Return` 记录两阶段每步边界与分段耗时。
- 结束时抓取诊断变量（真实轨迹、加噪观测、预测轨迹、虚拟自车状态、参考速度/车道、`R`、`miuR`、`Q`、实验参数等）保存为 `outputs/diagnostics_archive.pkl`。

### 3.2 三轮运行

| 运行 | run_id | 随机种子 | 说明 |
|---|---|---:|---|
| Run A（作者原样） | `run_A_author_original` | 未设置 | 不注入种子，仅记录初始 RNG 状态摘要 |
| Run B-1（固定种子） | `run_B_seed42_r1` | 42 | Cell 0 前注入 `np.random.seed(42)` |
| Run B-2（固定种子复跑） | `run_B_seed42_r2` | 42 | Cell 0 前注入 `np.random.seed(42)`，验证与 B-1 逐位一致 |

---

## 4. 三轮运行结果总览

| 运行 | 25 单元无异常 | 两阶段各 27 步 | 5 个 `.npy` 无 NaN/Inf | `Movie.mp4` | 总墙钟耗时 | 通过 |
|---|---:|---:|---:|---:|---:|---:|
| `run_A_author_original` | 是 | 是 | 是 | 480,878 bytes | 47.226 s | 是 |
| `run_B_seed42_r1` | 是 | 是 | 是 | 481,989 bytes | 45.835 s | 是 |
| `run_B_seed42_r2` | 是 | 是 | 是 | 481,989 bytes | 44.939 s | 是 |

- 三个 run 的 `executed_notebook.ipynb` 均为 25 个单元、0 个异常输出。
- 三个 run 的 `outputs/` 均含 `t.npy`、`State_EV_LOC.npy`、`Ref_Speed_EV.npy`、`Ref_Lane_EV.npy`、`State_SV.npy` 与 `diagnostics_archive.pkl`。
- 三个 run 的 `figures/` 均含 `Movie.mp4`、`trajectory_alignment.png`、`reference_speed_lane.png`、`timing_histogram.png`、`comparison_original.png`。
- 输出形状：`t` `(28,)`、`State_EV_LOC` `(8, 28)`、`Ref_Speed_EV` `(28,)`、`Ref_Lane_EV` `(28,)`、`State_SV` `(7,)`（object，每项为 1 辆车的轨迹 dict）。

---

## 5. 时间对齐、噪声与随机状态

### 5.1 时间索引与长度对齐

- 时间数组：`t = np.linspace(0, Ts*(K_N-1), K_N)`，`Ts=0.32 s`、`K_N=28`，范围 `0.0..8.64 s`，长度 28，步长 0.32 s。
- 真实轨迹 `V0..V6`：每辆车 `x, y, vx, vy, ax, ay, frames` 长度均为 28，时间索引有效；`frames` 严格递增。
- 加噪观测 `Y`：长度 28；每步含 8 项、每项形状 `(3,)`，其中前 7 项为 7 辆 SV 观测，第 8 项为 Cell 16/18 原地 `append` 的虚拟 EV 观测（原始代码行为，详见第 9 节）。
- 预测轨迹 `X_Pre`：长度 28，每步 7 辆车，每个预测数组形状 `(6, 26)`，即预测步数 `N=25` 对应 `N+1=26` 个时间点。
- 虚拟 EV 预测 `X_Pre_EV`：长度 28，每个数组形状 `(6, 26)`，与 `t[k]` 对齐，预测覆盖 `k..k+25`。
- 虚拟 EV 本地状态列表 `X_State_EV_LOC` 长度 29（Cell 16 写入 step 0 与 step 1，Cell 18 再追加 27 项）；输出 `State_EV_LOC` 形状 `(8, 28)`，取前 28 列，与 `X_State_EV_LOC[:, :28]` 完全一致（最大绝对差 0）。
- 虚拟 EV 全局状态列表 `X_State_EV_GLO` 长度 29；`Trajectory_EV_LOC` 长度 28，形状 `(8, 26)`。
- 实验参数核验：`K_N=28`、`Ts=0.32`、`N=25`、`index_EV=7`、`epsilon=0.1`、7 辆真实 SV + 虚拟 EV，`N_Car` 在 MPC 段为 8。
- 时间对齐总判定：三个 run 均为 `True`。

### 5.2 观测噪声与 RNG 状态

- 噪声模型：`y_k_i = [x, vx, y] + N(miuR, R)`，其中 `miuR = [0, 0, 0]`，`R = diag([1, 1, 1]) * 1e-5`。
- 实测噪声残差（`k=1..27`，7 辆车，共 567 个分量）：`max_abs ≈ 0.00861`，`std ≈ 0.00307`，与 `sqrt(1e-5) ≈ 0.00316` 一致。
- 初始 RNG 状态摘要（`MT19937`）：
  - Run A：`rng_before.state_sha256 = 1bffecdaa3330a2adb03c1ee2ab02b7154a628913812f645a65fbff480173e2c`（未设种子，随进程变化；记录用于说明不可逐位复现）
  - Run B-1：`rng_before.state_sha256 = 1890a47ff69ff3c47fda46610572353bb162ccf79e9b3f7151875404bb2dc7c1`（注入种子前记录）
  - Run B-2：`rng_before.state_sha256 = e93327abb18c9d81af6beaaf75acf8718cdc2262793bab3cf46263ed2d36eb82`（注入种子前记录）
  - Run B-1 与 B-2 注入 `np.random.seed(42)` 后，`rng_after.state_sha256` 均为 `81e4a510fb5de44b6d2236fbbac7fc64752d06577c53408cd82bd51d69a270f8`。
- 随机路径包括：Cell 13 观测噪声 `np.random.multivariate_normal`，以及 IAIMM-KF `EstimateUncertainty` 中从离线参数集合抽样 `np.random.randint`。固定种子 42 后两轮完全一致。

---

## 6. IPOPT 求解状态统计

三轮每轮总调用均为 **536 次**；来源分布一致：`IAIMM_KF.ProjectSpeed` 454 次（预测段）、`Initialization_EV` 1 次（MPC 初始化）、`ISA_MPC.ProjectSpeed` 54 次（MPC 规划段，27 步 × 2 个激活模式）、`ISA_MPC.MT_MPC` 27 次（MPC 规划段，27 步）。无异常抛出（`error` 列为空）。

按 `(phase, source, return_status)` 聚合：

| phase | source | return_status | Run A | B-1 | B-2 |
|---|---|---|---:|---:|---:|
| `init_6_2` | `Initialization_EV` | `Solve_Succeeded` | 1 | 1 | 1 |
| `mpc_6_2` | `ISA_MPC.MT_MPC` | `Solve_Succeeded` | 27 | 27 | 27 |
| `mpc_6_2` | `ISA_MPC.ProjectSpeed` | `Solve_Succeeded` | 54 | 54 | 54 |
| `prediction_6_1` | `IAIMM_KF.ProjectSpeed` | `Solve_Succeeded` | 441 | 440 | 440 |
| `prediction_6_1` | `IAIMM_KF.ProjectSpeed` | `Infeasible_Problem_Detected` | 13 | 14 | 14 |
| **合计** |  |  | **536** | **536** | **536** |

- 非成功状态全部为 `Infeasible_Problem_Detected`，全部来自预测段 `IAIMM_KF.ProjectSpeed` 的 QCQP 调用；Run A 为 13 次，Run B-1/B-2 为 14 次（差异来自不同观测噪声样本）。
- 原代码未检查 `return_status`，在非成功调用后继续使用 IPOPT 返回的最后迭代值；本任务只记录，不修改。
- 详细记录见各 run 的 `solver_status.csv`。

---

## 7. 两阶段每步耗时统计（ms）

`timing.csv` 中 `phase` 明确区分 `prediction_6_1`（Cell 13，6.1 IAIMM-KF 预测段）与 `mpc_6_2`（Cell 18，6.2 MPC 规划段），每阶段 27 步。

### 7.1 Run A（`run_A_author_original`）

| phase | 步数 | 总耗时 | 均值 | P50 | P95 | P99 | Max | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prediction_6_1` | 27 | 3919.206 | 145.156 | 140.346 | 174.850 | 189.074 | 191.710 | 128.264 |
| `mpc_6_2` | 27 | 2866.778 | 106.177 | 97.115 | 148.682 | 152.554 | 153.261 | 76.885 |

### 7.2 Run B-1（`run_B_seed42_r1`）

| phase | 步数 | 总耗时 | 均值 | P50 | P95 | P99 | Max | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prediction_6_1` | 27 | 3772.628 | 139.727 | 135.618 | 173.896 | 188.382 | 190.064 | 124.027 |
| `mpc_6_2` | 27 | 2586.798 | 95.807 | 85.737 | 138.863 | 148.659 | 150.947 | 70.116 |

### 7.3 Run B-2（`run_B_seed42_r2`）

| phase | 步数 | 总耗时 | 均值 | P50 | P95 | P99 | Max | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prediction_6_1` | 27 | 4211.158 | 155.969 | 148.087 | 201.699 | 212.619 | 214.650 | 129.196 |
| `mpc_6_2` | 27 | 2820.562 | 104.465 | 94.656 | 150.411 | 156.138 | 157.549 | 79.195 |

- 每步耗时包含该步观测噪声采样、排序、IMM-KF/MPC 全部车辆/模式计算及求解器调用；`timing.csv` 另含 `sort_ms`、`imm_kf_final_ms`、`isa_mpc_final_ms`、各来源求解器累计耗时与 `n_solver_calls`。
- 耗时受机器负载影响，Run B-1/B-2 数值输出逐位一致，但墙钟耗时存在正常波动。

---

## 8. 固定种子双次复现性（Run B-1 vs Run B-2）

结论：**逐位一致（bitwise equal）**。

| 输出文件 | SHA256（B-1 = B-2） | 文件逐位一致 | 数组逐位一致 |
|---|---|---:|---:|
| `t.npy` | `3c96bfedcb54fdfeb024b7ca9db49bee392adad5fd1596315cd7db65a98556d8` | 是 | 是 |
| `State_EV_LOC.npy` | `c306feb830ddd2b6ecbe2799582d4aa085d6d52bd4cfc48474c01b98d0daf87d` | 是 | 是 |
| `Ref_Speed_EV.npy` | `17b8f7d65c1ec8cfb4e09f22bb3ae20f02d63668a746292b6ad54ed66ff25321` | 是 | 是 |
| `Ref_Lane_EV.npy` | `0408cc7fdf624e8b00b03a551bcf876d37fe1146959944b76f8b8fef22918034` | 是 | 是 |
| `State_SV.npy` | `be85e750893b144b53dc4c0bd5ccc679f4da42fb8bf873c0aeca879e7f572341` | 是 | 是 |

- 两轮 `Movie.mp4` SHA256 也一致：`1ea328881bac5020e3ef948cbb234beedbf30ae0602c66564561d4642e389f8d`（481,989 bytes）。
- 两轮诊断归档中的 `Y`、`X_Pre_EV`、`State_EV_LOC` 等数组逐位一致。
- 两轮 IPOPT 状态聚合完全相同（`Solve_Succeeded` 522、`Infeasible_Problem_Detected` 14）。
- 说明：同一环境下固定 NumPy 种子后，含观测噪声与不确定性抽样的 CASE 4 流程可完全重复。

---

## 9. 与原始 5 个 `.npy` 基线对照

基线位于 `Implementation/CASE_4_ISAMPC_HDDATA_SIM/`，只读比对。所有 run 的 5 个输出形状均与基线一致，且无 NaN/Inf。

| 文件 | 指标 | Run A | B-1 | B-2 |
|---|---|---:|---:|---:|
| `t.npy` | MaxAbsDiff / RMSE | 0 / 0 | 0 / 0 | 0 / 0 |
| `State_EV_LOC.npy` | MaxAbsDiff / RMSE | 0.008038 / 0.001409 | 0.110228 / 0.018163 | 0.110228 / 0.018163 |
| `Ref_Speed_EV.npy` | MaxAbsDiff / RMSE | 0.255240 / 0.060239 | 0.503001 / 0.118449 | 0.503001 / 0.118449 |
| `Ref_Lane_EV.npy` | MaxAbsDiff / RMSE / 车道匹配率 | 0 / 0 / 1.0 | 0 / 0 / 1.0 | 0 / 0 / 1.0 |
| `State_SV.npy` | MaxAbsDiff / RMSE / 帧匹配率 | 0 / 0 / 1.0 | 0 / 0 / 1.0 | 0 / 0 / 1.0 |

分析：

- `t.npy`、`Ref_Lane_EV.npy`、`State_SV.npy` 与基线完全一致；`State_SV.npy` 的 7 辆车全部字段、`frames` 与基线逐位一致（`n_compared=1379`）。
- `State_EV_LOC.npy` 与 `Ref_Speed_EV.npy` 存在小幅数值差异，符合预期：
  - 原始代码对观测加入多元高斯噪声（`R=1e-5`），Run A 未固定种子，Run B 固定种子 42 但与原作者的随机序列不同；
  - 原始代码使用 MA57，本次按 README 在运行时移除 MA57，使用 IPOPT 默认 MUMPS 5.8.2，求解器数值路径不同；
  - 预测段少量 `Infeasible_Problem_Detected` 调用原代码未检查并继续使用最后迭代值，噪声样本变化会改变其出现位置与后续参考速度。
- 参考车道（`Ref_Lane_EV`）与真实轨迹（`State_SV`）完全一致，说明场景输入与车道判定流程复现正确。
- 完整逐项结果见 `reproduction/CASE_4/comparison_summary.json`。

---

## 10. 原始代码观察项（只记录、未修改）

1. **MA57 依赖与 README 回退**：原始 `IAIMM_KF.py`、`Initialization_EV.py`、`ISA_MPC.py` 均在 IPOPT options 中指定 `"ipopt.linear_solver": "ma57"`；当前环境未安装 HSL/MA57，按 README 在运行时移除该选项，实际使用 IPOPT 3.14.19 默认 MUMPS 5.8.2。
2. **`Y` 列表被原地追加虚拟 EV 观测**：Cell 16 执行 `Y_rank_0 = Y[0]; Y_rank_0.append(Y_EV[0])`，Cell 18 每步执行 `Y_rank_k = Y[k]; Y_rank_k.append(Y_EV[k])`，因此保存的诊断变量 `Y[k]` 每步为 8 项（7 辆 SV + 虚拟 EV），而非 7 项。原 Notebook 行为，未修改。
3. **虚拟 EV 状态列表长度比输出多 1**：Cell 16 预先写入 step 0 与 step 1，Cell 18 再追加 27 个 `state_k_plus_1`，因此 `X_State_EV_LOC` / `X_State_EV_GLO` / `Y_EV` 长度为 29；Cell 20 只取前 `K_N=28` 列写入 `State_EV_LOC`。已核验输出与 `X_State_EV_LOC[:, :28]` 完全一致。
4. **Cell 20 的 `Ref_Lane_SV_5` / `Ref_Speed_SV_5` 赋值使用残留循环变量 `k`**：Cell 20 第一个循环变量为 `i`，但循环体内使用 `Ref_Lane_SV_5[k]` / `Ref_Speed_SV_5[k]`，`k` 为 Cell 18 结束后残留的 `27`，导致这两个临时数组仅最后一次索引被写入；两者未保存到 `.npy`，不影响 5 个基线输出。原 Notebook 行为，未修改。
5. **Cell 18 使用 Cell 13 残留的 `car_index`**：Cell 18 中 `y_k = Y[k][car_index]` 使用 Cell 13 循环结束后残留的 `car_index`；该 `y_k` 变量后续未参与 `MPC.Final_Return` 调用（传入的是 `Y_EV[k]`），未观察到功能影响。原 Notebook 行为，未修改。
6. **IPOPT 返回状态未检查**：`IAIMM_KF.ProjectSpeed` 的 QCQP 在预测段出现 `Infeasible_Problem_Detected`（Run A 13 次，Run B 14 次），原始代码未检查 `return_status` 并继续使用 IPOPT 返回的最后迭代值；本次只记录，不提前修复。
7. **随机性来源**：观测噪声 `np.random.multivariate_normal(miuR, R)` 与不确定性估计 `EstimateUncertainty` 中的 `np.random.randint` 共同影响结果；Run A 未设种子，不能要求逐位复现；Run B 固定种子 42 后两次运行逐位一致。
8. **HighD 适用范围**：HighD 数据仅用于原始方法在真实交通轨迹上的离线预测与规划验证，不代表半挂卡车实车验证。

---

## 11. 验收检查结果

1. `git status --short Implementation/`：空；`git diff Implementation/`：空（0 字节）。
2. 三个 run 的 `executed_notebook.ipynb`：均 25 个单元、0 个异常输出；`timing.csv` 中 `prediction_6_1` 与 `mpc_6_2` 各 27 步均记录；5 个 `.npy` 无 NaN/Inf；`Movie.mp4` 均生成（Run A 480,878 bytes；B-1/B-2 481,989 bytes）。
3. 独立核验：
   - `run_B_seed42_r1` 与 `run_B_seed42_r2` 的 5 个 `.npy` 文件 SHA256 与数组逐位一致，`Movie.mp4` 也一致；
   - `solver_status.csv` 按 `(phase, source, return_status)` 聚合结果见第 6 节；
   - `timing.csv` 两阶段 P50/P95/P99/Max 见第 7 节；
   - 与原始 5 个 `.npy` 的形状、NaN/Inf、MaxAbsDiff、RMSE、车道/帧匹配率见第 9 节。
4. 中文文档：本报告与各 run 的 `summary.md` 均为中文且包含运行、对齐、求解器、耗时、基线与范围声明内容。

---

## 12. 产物清单

- 汇总：`reproduction/CASE_4/comparison_summary.json`、`reproduction/CASE_4/input_validation.json`、`reproduction/CASE_4/environment.txt`
- 三轮运行目录：
  - `reproduction/CASE_4/run_A_author_original/`
  - `reproduction/CASE_4/run_B_seed42_r1/`
  - `reproduction/CASE_4/run_B_seed42_r2/`
  - 每个 run 含：`manifest.json`、`summary.md`、`environment.txt`、`source_hashes.txt`、`execution.log`、`executed_notebook.ipynb`、`solver_status.csv`、`timing.csv`、`hook_meta.json`、`outputs/`（5 个 `.npy` + `diagnostics_archive.pkl`）、`figures/`（4 个 PNG + `Movie.mp4`）、`workdir/`（隔离工作副本）
- 脚本：`reproduction/scripts/run_case4_g0.py`、`reproduction/scripts/g0_case4_hook.py`
- 报告：`reproduction/G0_CASE4_REPRODUCTION_REPORT.md`
