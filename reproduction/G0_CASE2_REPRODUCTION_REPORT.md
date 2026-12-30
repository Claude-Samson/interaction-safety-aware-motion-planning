# G0-3 CASE 2 原始 SC-MPC 复现报告（Wave 2-A）

> 日期：2026-12-30  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 工作树：`/home/xfyai/workspace/projects/.worktrees/interaction-safety-aware-motion-planning/g0-case2`  
> 分支：`feat/g0-case2-repro`（基于 `feat/isa-mpc-original-reproduction @ 4f1d4e0`）  
> 原始算法基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`  
> 隔离环境：`/home/xfyai/miniforge3/envs/isa-mpc-py310`（Python 3.10.12，CasADi 3.8.2，IPOPT 3.14.19 / MUMPS 5.8.2）  
> 结论：**G0 CASE 2（SC-MPC）原始复现通过；固定种子双次运行逐位一致；存在原始实现观察项，均只记录、未修改**

---

## 1. 范围与约束核对

- 严格未修改 `Implementation/` 下任何 `.py`、`.ipynb`、`.mat`、`.npy`；验收时 `git status --short Implementation/` 与 `git diff Implementation/` 均为空。
- 仅在允许范围内新增：
  - `reproduction/scripts/g0_case2_hook.py`
  - `reproduction/scripts/run_case2_g0.py`
  - `reproduction/CASE_2/**`
  - `reproduction/G0_CASE2_REPRODUCTION_REPORT.md`
- 未修改 `reproduction/CASE_1/**`、`CASE_3/**`、`CASE_4/**`、`reproduction/.gitignore`、`reproduction/G0_baseline_source_hashes.txt` 及既有 CASE 1 脚本。
- 每次运行将 `Implementation/CASE_2_SCMPC_SIM` 复制到 `reproduction/CASE_2/<run_id>/workdir/`（排除 `__pycache__`、`.ipynb_checkpoints`、原始 `Movie.mp4`）；`source_hashes.txt` 逐项校验复制前后 SHA256，三轮各 11 个文件全部 `OK`。
- 运行时仅在 `casadi.Opti.solver` 层按 README 说明移除 `"ipopt.linear_solver": "ma57"`（回退至默认 MUMPS 5.8.2）；在 IPython 启动层将 `%matplotlib auto` 映射为 `inline` 并设置 `MPLBACKEND=Agg`。未改动任何算法逻辑、模型或 Notebook 单元。

---

## 2. 三轮独立运行总览

| 运行 | run_id | 随机种子 | 19 单元 | 代码单元 | 99 步记录 | 总墙钟耗时 | 通过 |
|---|---|---:|---|---:|---:|---:|---|
| Run A（作者原样） | `run_A_author_original` | 未设置 | 是 | 9 | 99/99 | 129.472 s | 是 |
| Run B-1（固定种子） | `run_B_seed42_r1` | 42 | 是 | 9 | 99/99 | 116.632 s | 是 |
| Run B-2（固定种子复跑） | `run_B_seed42_r2` | 42 | 是 | 9 | 99/99 | 105.864 s | 是 |

- 三轮 `executed_notebook.ipynb` 均为 19 个单元（9 个代码单元），错误输出 0 个。
- 三轮均生成 4 个 `.npy`（`t.npy`、`State_EV_LOC.npy`、`Ref_Speed_EV.npy`、`Ref_Lane_EV.npy`）、`diagnostics_archive.pkl`、4 张 PNG、`solver_status.csv`、`timing.csv`、`manifest.json`、`summary.md`。
- 完整性检查（三轮一致）：
  - 时间数组长度 100，范围 `0.0 .. 31.68 s`，步长 0.32 s；
  - `State_EV_LOC` 形状 `(8, 100)`，`Ref_Speed_EV` 与 `Ref_Lane_EV` 形状 `(100,)`；
  - 全部输出数组无 NaN/Inf；
  - `X_State` 长度 100（每步 6 辆车），`Control_EV` 长度 100（形状 `(3, 25)`），`Prio_List` 与 `Ref_Speed_All` 长度 100；
  - 模式概率 `MU` 长度 100，非负违规 0，归一化违规 0，None 计数 0；
  - 占用 `OCC_SV` 无效项 0，有效数组形状均为 `(4, 26)`（Run A/B-1/B-2 检查数组数分别为 430，None 170/170/170 项为未激活或初始占位，符合原始语义）；
  - `Movie.mp4` 均成功生成：Run A 790,582 bytes；Run B-1 784,745 bytes；Run B-2 784,745 bytes。
- Hook 元数据：三轮均 `linear_solver_removed_ma57=true`、`matplotlib_auto_patched=true`、`n_steps_started=99`、`n_steps_ended=99`、`hook_errors=[]`；Run A 记录了未设种子时的初始 NumPy RNG 状态摘要（MT19937，pos=623）。

---

## 3. IPOPT 求解状态统计

三轮的调用总数、来源分布与 `(source, return_status)` 聚合完全一致：

| 来源 `source` | `Solve_Succeeded` | `Infeasible_Problem_Detected` | 合计 |
|---|---:|---:|---:|
| `Initialization_EV` | 1 | 0 | 1 |
| `IAIMM_KF.ProjectSpeed` | 921 | 43 | 964 |
| `SC_MPC.ProjectSpeed` | 198 | 0 | 198 |
| `SC_MPC.MT_MPC` | 99 | 0 | 99 |
| **合计** | **1219** | **43** | **1262** |

- 非成功状态全部为 `Infeasible_Problem_Detected`，全部来自 `IAIMM_KF.ProjectSpeed`；无异常抛出（`error` 列为空）。
- 非成功调用步号（三轮相同，共 42 个唯一步号）：`1–24, 26, 27, 29–35, 49–57`（其中第 30 步出现 2 次非成功调用）。
- 原代码未检查 `return_status/success`，继续使用 IPOPT 返回的最后迭代值；G0 仅记录，未修改。
- `SC_MPC.ProjectSpeed` 共 198 次 = 每步 2 个激活 EV 模式 × 99 步（EV 位于 1 号车道时第三个模式为 `None`，跳过调用）；`SC_MPC.MT_MPC` 共 99 次 = 每步 1 次 EV 轨迹规划。

---

## 4. 每步耗时统计（99 步，ms）

### 4.1 总步耗

| 运行 | 总耗时 | 均值 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Run A | 19888.521 | 200.894 | 191.651 | 250.891 | 261.409 | 268.943 |
| Run B-1 | 21290.586 | 215.056 | 207.504 | 262.710 | 296.684 | 352.159 |
| Run B-2 | 19621.106 | 198.193 | 194.582 | 220.849 | 242.318 | 260.813 |

### 4.2 分项耗时（Run A，单位 ms）

| 分项 | 均值 | P50 | P95 | P99 | Max | 总计 |
|---|---:|---:|---:|---:|---:|---:|
| `Priority_Sort.Sort` | 0.158 | 0.147 | 0.195 | 0.252 | 0.265 | 15.683 |
| `IAIMM_KF.Final_Return` | 49.326 | 46.201 | 66.804 | 83.753 | 92.789 | 4883.264 |
| `CAM.Final_Return` | 0.093 | 0.091 | 0.144 | 0.161 | 0.174 | 9.161 |
| `SC_MPC.Final_Return` | 151.068 | 143.324 | 185.056 | 202.489 | 206.363 | 14955.729 |
| SC-MPC 占用构造 `ScenarioObstacleRealization` | 105.514 | 99.612 | 134.885 | 145.303 | 149.963 | 10445.905 |
| SC-MPC 优化求解 `SC_MPC.ProjectSpeed` | 7.709 | 7.553 | 9.516 | 10.311 | 14.003 | 763.198 |
| SC-MPC 优化求解 `SC_MPC.MT_MPC` | 35.234 | 33.629 | 45.298 | 51.311 | 53.683 | 3488.193 |
| SC-MPC 优化求解合计 | 42.943 | 41.253 | 53.627 | 60.575 | 67.686 | 4251.391 |
| `IAIMM_KF.ProjectSpeed` 求解 | 37.193 | 34.953 | 49.978 | 63.788 | 81.349 | 3682.141 |

### 4.3 分项耗时（Run B-1，单位 ms）

| 分项 | 均值 | P50 | P95 | P99 | Max | 总计 |
|---|---:|---:|---:|---:|---:|---:|
| `Priority_Sort.Sort` | 0.168 | 0.156 | 0.213 | 0.260 | 0.424 | 16.609 |
| `IAIMM_KF.Final_Return` | 52.311 | 49.506 | 69.046 | 105.151 | 123.766 | 5178.838 |
| `CAM.Final_Return` | 0.096 | 0.095 | 0.158 | 0.167 | 0.171 | 9.540 |
| `SC_MPC.Final_Return` | 162.220 | 156.821 | 194.460 | 217.729 | 302.802 | 16059.795 |
| SC-MPC 占用构造 `ScenarioObstacleRealization` | 111.848 | 106.485 | 143.304 | 160.484 | 232.879 | 11072.986 |
| SC-MPC 优化求解 `SC_MPC.ProjectSpeed` | 8.354 | 8.084 | 10.791 | 12.188 | 13.518 | 827.086 |
| SC-MPC 优化求解 `SC_MPC.MT_MPC` | 39.243 | 38.213 | 47.970 | 53.435 | 60.616 | 3885.051 |
| SC-MPC 优化求解合计 | 47.597 | 46.609 | 59.132 | 65.629 | 70.395 | 4712.137 |
| `IAIMM_KF.ProjectSpeed` 求解 | 39.656 | 37.195 | 51.171 | 80.487 | 105.367 | 3925.941 |

### 4.4 分项耗时（Run B-2，单位 ms）

| 分项 | 均值 | P50 | P95 | P99 | Max | 总计 |
|---|---:|---:|---:|---:|---:|---:|
| `Priority_Sort.Sort` | 0.153 | 0.146 | 0.182 | 0.213 | 0.504 | 15.163 |
| `IAIMM_KF.Final_Return` | 47.620 | 46.068 | 57.365 | 84.255 | 96.428 | 4714.365 |
| `CAM.Final_Return` | 0.088 | 0.089 | 0.100 | 0.114 | 0.159 | 8.667 |
| `SC_MPC.Final_Return` | 150.100 | 147.421 | 169.637 | 177.387 | 178.116 | 14859.879 |
| SC-MPC 占用构造 `ScenarioObstacleRealization` | 103.604 | 102.268 | 112.360 | 122.872 | 129.570 | 10256.837 |
| SC-MPC 优化求解 `SC_MPC.ProjectSpeed` | 7.780 | 7.557 | 9.193 | 11.272 | 13.075 | 770.260 |
| SC-MPC 优化求解 `SC_MPC.MT_MPC` | 36.082 | 34.146 | 50.041 | 53.355 | 56.261 | 3572.118 |
| SC-MPC 优化求解合计 | 43.862 | 41.549 | 58.200 | 63.949 | 64.246 | 4342.379 |
| `IAIMM_KF.ProjectSpeed` 求解 | 36.058 | 34.371 | 45.290 | 63.138 | 84.567 | 3569.743 |

- 结论：SC-MPC 单步耗时主要由**占用构造**（约 104–112 ms，占总步耗约 52%）与 **IAIMM-KF / SC-MPC 优化求解**构成；`SC_MPC.MT_MPC` 求解约 35–39 ms，`IAIMM_KF.ProjectSpeed` 约 36–40 ms。墙钟耗时随机器负载波动，不参与逐位复现性判定。

---

## 5. 与原始 `.npy` 基线对照

只读比较 `Implementation/CASE_2_SCMPC_SIM/` 下 4 个原始 `.npy`（形状、NaN/Inf、MaxAbsDiff、RMSE、车道匹配率）：

| 文件 | 运行 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |
|---|---|---|---:|---:|---:|
| `t.npy` | Run A / B-1 / B-2 | 是 | 0.0 | 0.0 | — |
| `State_EV_LOC.npy` | Run A | 是 | 1.967050 | 0.548416 | — |
| `State_EV_LOC.npy` | Run B-1 / B-2 | 是 | 3.201412 | 0.579480 | — |
| `Ref_Speed_EV.npy` | Run A | 是 | 10.076692 | 1.389564 | — |
| `Ref_Speed_EV.npy` | Run B-1 / B-2 | 是 | 11.317764 | 2.121029 | — |
| `Ref_Lane_EV.npy` | Run A / B-1 / B-2 | 是 | 0.0 | 0.0 | **1.0** |

- 所有数组形状与原始基线一致；`Ref_Lane_EV` 在全部 100 帧与原始结果完全一致（车道匹配率 1.0）；`t.npy` 完全一致。
- `State_EV_LOC` 与 `Ref_Speed_EV` 存在差异，主要来源：
  1. **SC-MPC 场景采样随机性**：`SC_MPC.ScenarioObstacleRealization`（`SC_MPC.py:146`）使用 `np.random.uniform`，`SamplingGeneration`（`SC_MPC.py:239,244`）使用 `np.random.randint`；作者原始 `.npy` 未记录随机种子，Run A 未固定种子，Run B 固定 `seed=42`，三者对应不同采样实现，进而改变障碍占用边界、EV 参考速度与轨迹。
  2. **线性求解器差异**：原 README 默认 MA57，本环境 MA57 不可用，按 README 回退 MUMPS；数值迭代路径差异会叠加到优化解上。
  3. 三轮输出均无 NaN/Inf，说明上述差异不是数值发散。

---

## 6. Run B-1 与 Run B-2 固定种子可复现性

在 Cell 0 之前仅注入 `np.random.seed(42)` 的两次独立运行：

- 4 个输出 `.npy` 的 SHA256 逐文件完全一致（`t.npy`、`State_EV_LOC.npy`、`Ref_Speed_EV.npy`、`Ref_Lane_EV.npy` 全 True）；
- 17 个诊断变量（`MU`、`M`、`X_State`、`X_Pre`、`OCC_SV`、`Control_EV`、`Prio_List`、`Ref_Speed_All`、`X_Hat`、`P`、`Y`、`Ref_Speed`、`Ref_Lane`、`X_State_EV_LOC`、`X_State_EV_GLO`、`Trajectory_EV_LOC`、`X_Po_All`）逐元素完全一致；
- IPOPT 调用总数、来源分布、状态分布与 `(source, return_status)` 聚合完全一致；
- 仅墙钟耗时因机器负载不同存在差异（属预期）。
- 结论：**在相同环境与固定 NumPy 种子下，原始 CASE 2 SC-MPC 实现具备逐位可复现性**。

Run A（未固定种子）与 Run B-1（seed=42）之间存在差异：`State_EV_LOC` MaxAbsDiff 2.686469、`Ref_Speed_EV` MaxAbsDiff 11.317764、`OCC_SV` MaxAbsDiff 97.091015、`MU` MaxAbsDiff 0.332356、`Ref_Lane_EV` 完全一致；符合 SC-MPC 采样随机性的预期。

---

## 7. CASE 2 与 CASE 1 配置差异

| 项目 | CASE 1（ISA-MPC） | CASE 2（SC-MPC） |
|---|---|---|
| EV 规划模块/类 | `ISA_MPC.py` / `ISA_MPC` | `SC_MPC.py` / `SC_MPC` |
| 占用构造方法 | `SafetyAwareOccupancy` + `GMM_Model`（高斯混合，`epsilon=0.8`） | `ScenarioObstacleRealization` + `SamplingGeneration`（场景采样，`K_SCMPC=15`） |
| EV 安全/采样参数 | `epsilon=0.8` | `K_SCMPC=15`（无 `epsilon`） |
| `K_sampling` | 30（`IAIMM_KF` 方差采样符号 `LongSampSymb/LatSampSymb`） | 30（`SC_MPC` 按选中模式进行场景采样） |
| `IAIMM_KF` 方差输出 | 返回 `X_Var/Y_Var` | 不返回 `X_Var/Y_Var`，无采样符号 |
| Notebook 保存 `.npy` | 7 个（含 `Ref_Speed_SV4`、`Ref_Lane_SV4`、`State_SV4`） | 4 个（`t`、`State_EV_LOC`、`Ref_Speed_EV`、`Ref_Lane_EV`） |
| 仿真路径中的 RNG | ISA-MPC 占用路径无 `np.random` | `SC_MPC.py:146` 使用 `np.random.uniform`，`SC_MPC.py:239,244` 使用 `np.random.randint` |
| 共同参数 | `Ts=0.32`、`N=25`、`K_N=100`（99 次更新）、`N_Car=6`、`index_EV=5`、`N_Lane=3`、`N_M=7`、`N_M_EV=3`、`kb=3`、`index_Bro=3`、`ispeed_EV=105 km/h`、相同初始状态、`Q/R`、`Th_short=1.5`、`Th_long=2`、`SpeedLim`、`Weight`、车辆尺寸 `4.3 m × 1.8 m` | 与 CASE 1 相同 |

---

## 8. 原始实现观察记录（G0 仅记录、未修改，留待 G1 审查）

1. **场景采样上界与未使用样本行**：`Implementation/CASE_2_SCMPC_SIM/SC_MPC.py:146` 使用 `np.random.uniform(0, 1, K_SCMPC)` 并按 CDF 区间计数；若模式概率之和与 1 存在数值偏差或样本落在边界外，部分样本可能未被计数，而 `temp_x_po/temp_y_po` 以 `np.ones(...)` 初始化（`SC_MPC.py:152-153`），未使用行保留值 `1`，会进入后续 `np.max/np.min` 的占用边界计算。G0 仅记录，未修改。
2. **采样索引上界遗漏最后一个样本**：`SC_MPC.py:239,244` 使用 `np.random.randint(0, len(K_set_lon) - 1)`；NumPy 的 `high` 不包含在抽样范围内，索引 `len(K_set_lon)-1` 永远无法被抽到。G0 未修改。
3. **QCQP 不可行状态未被检查**：三轮运行中 `IAIMM_KF.ProjectSpeed` 均有 43 次 IPOPT 返回 `Infeasible_Problem_Detected`（共 42 个唯一步号），原代码未检查 `return_status/success`，继续使用求解器返回的最后迭代值。G0 仅记录调用序号、步号与状态，未修改。
4. **SC-MPC 随机性未固定种子**：原 Notebook 未调用 `np.random.seed`，作者原始 `.npy` 无法逐位复现；G0 通过 Run B 固定 `seed=42` 验证了同种子逐位可复现性，Run A 保留作者原样运行。
5. **MA57 不可用与 README 回退**：`SC_MPC.py:500,560`、`IAIMM_KF.py:401`、`Initialization_EV.py:181` 均显式设置 `ipopt.linear_solver="ma57"`；本环境未安装 HSL/MA57，G0 仅在 `casadi.Opti.solver` 层移除该选项，回退至 IPOPT 默认 MUMPS 5.8.2（G0-1 已验证）。
6. **Headless Matplotlib 兼容**：原 Notebook Cell 2 含 `%matplotlib auto`，G0 仅在 IPython 启动层将 `auto` 映射为 `inline` 并设置 `MPLBACKEND=Agg`，原 `main.ipynb` 未修改；Cell 16 仍原样通过 `ffmpeg` 生成 `Movie.mp4`。

---

## 9. 验收项逐条核对

- [x] `git status --short Implementation/` 为空；`git diff Implementation/` 为空。
- [x] 复用已有 Python 3.10.12 隔离环境 `/home/xfyai/miniforge3/envs/isa-mpc-py310`，未新建虚拟环境或重装依赖；环境快照输出至 `reproduction/CASE_2/environment.txt`。
- [x] 三轮运行 `run_A_author_original`、`run_B_seed42_r1`、`run_B_seed42_r2` 全部完成；19 个 Notebook 单元无异常；99 步均记录；4 个 `.npy` 无 NaN/Inf；`Movie.mp4` 均生成。
- [x] 每次运行均有 `manifest.json`、`environment.txt`、`source_hashes.txt`、`solver_status.csv`、`timing.csv`、`summary.md`、`executed_notebook.ipynb`、`outputs/`、`figures/`、`workdir/`。
- [x] `solver_status.csv` 已按 `(source, return_status)` 聚合统计；调用来源全部准确识别为 `Initialization_EV`、`IAIMM_KF.ProjectSpeed`、`SC_MPC.ProjectSpeed`、`SC_MPC.MT_MPC`（无 `UNKNOWN`）。
- [x] `timing.csv` 记录 99 步总步耗及 `Priority_Sort.Sort`、`IAIMM_KF.Final_Return`、`CAM.Final_Return`、`SC_MPC.Final_Return`、SC-MPC 占用构造与优化求解耗时，并计算均值、P50、P95、P99、Max。
- [x] 独立核验 `run_B_seed42_r1` 与 `run_B_seed42_r2` 输出逐位一致（`.npy` SHA256 一致、17 个诊断变量逐元素一致、求解器统计一致）。
- [x] 与原始 4 个 `.npy` 完成只读量化对照（形状、NaN/Inf、MaxAbsDiff、RMSE、车道匹配率）。
- [x] CASE 2 与 CASE 1 配置差异已汇总至 `reproduction/CASE_2/comparison_summary.json` 与本文第 7 节。
- [x] 中文报告与各 run 中文 `summary.md` 已生成。
- [x] 原始实现观察项明确标注「G0 仅记录、未修改，留待 G1 审查」。

---

## 10. 产物索引

- `reproduction/scripts/run_case2_g0.py`
- `reproduction/scripts/g0_case2_hook.py`
- `reproduction/CASE_2/environment.txt`
- `reproduction/CASE_2/comparison_summary.json`
- `reproduction/CASE_2/run_A_author_original/`
- `reproduction/CASE_2/run_B_seed42_r1/`
- `reproduction/CASE_2/run_B_seed42_r2/`
- `reproduction/CASE_2/.wave2_done.json`
- `reproduction/G0_CASE2_REPRODUCTION_REPORT.md`
