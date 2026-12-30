# G0 CASE 1 原始 ISA-MPC 复现报告（G0-0 / G0-1 / G0-2）

> 日期：2026-12-30  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 工作树：`/home/xfyai/workspace/projects/.worktrees/interaction-safety-aware-motion-planning/g0-case1`  
> 分支：`feat/g0-case1-repro`  
> HEAD：`b86b939d1497ce1c2b973d157fff78b44e861573`  
> 原始算法基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`  
> 结论：**G0 CASE 1 复现通过（存在原始实现固有观察项，均只记录、未修改）**

---

## 1. G0-0 基线冻结

- 当前分支：`feat/g0-case1-repro`
- 当前 HEAD：`b86b939d1497ce1c2b973d157fff78b44e861573`
- 原始算法基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`
- 运行前 `git status --short Implementation/`：空（干净）
- 已生成 `reproduction/G0_baseline_source_hashes.txt`，覆盖 CASE 1–4 全部 `.ipynb`、`.py`、`Model_Parameters.mat` 与输入/原始 `.npy`，共 **62 个文件**，逐项记录 SHA256 与 Git blob SHA，并排除 `__pycache__` 与 `.ipynb_checkpoints`。
- 每次运行均从 `Implementation/CASE_1_ISAMPC_SIM` 复制到独立 `workdir/`；`source_hashes.txt` 逐项校验复制前后 SHA256 一致（每个 run 14 个文件全部 `OK`），原始目录从未被 Notebook 写入。
- 运行期间未修改 `Implementation/` 下任何文件；验收时 `git status --short Implementation/` 为空、`git diff Implementation/` 为空。

---

## 2. G0-1 Python 3.10.12 隔离环境与 CasADi/IPOPT 验收

### 2.1 环境

- 环境路径：`/home/xfyai/miniforge3/envs/isa-mpc-py310`
- Python：`3.10.12`（conda-forge 精确版本）
- 关键依赖（完整清单见 `reproduction/CASE_1/environment.txt`）：

| 组件 | 版本 |
|---|---:|
| Python | 3.10.12 |
| numpy | 1.26.4（满足 `<2`） |
| scipy | 1.15.3 |
| matplotlib | 3.10.9 |
| casadi | 3.8.2 |
| scikit-image | 0.21.0（README 强制版本） |
| ipykernel | 7.3.0 |
| nbclient | 0.11.0 |
| nbconvert | 7.17.2 |
| ffmpeg | 6.1.1-3ubuntu5 |

- 导入检查通过：`numpy`、`scipy`、`matplotlib`、`casadi`、`skimage.measure.find_contours`、`nbclient`。
- `Model_Parameters.mat` 读取通过：顶层键 `['Model_Parameters']`，字段 `m0..m6`，每个模式包含 `Lon/Lat/K_set_lon/K_set_lat` 及部分模式的 `std_y`。
- 原始输出保存于 `reproduction/CASE_1/env_check.log` 与 `reproduction/CASE_1/environment.txt`。

### 2.2 MA57 与默认线性求解器

- **MA57 显式测试失败**：设置 `{"ipopt.linear_solver": "ma57"}` 后求解最小 NLP，返回 `Invalid_Option`：
  `Solver failed ... return_status is 'Invalid_Option'`（当前环境未安装 HSL/MA57）。
- **默认求解器测试成功**：按 README 说明移除 `ipopt.linear_solver` 后求解通过，IPOPT 版本 `3.14.19`，默认线性求解器为 **MUMPS 5.8.2**。
- `to_function(...)` 返回的 callable 调用后 `fn.stats()` 可获取：`return_status`、`success`、`iter_count`、`unified_return_status` 等字段；`t_wall_total` 不在该 stats 字典中（缺失），因此每次调用耗时由运行时 hook 使用 `time.perf_counter()` 单独测量。
- 运行时仅在 `casadi.Opti.solver` 层按 README 移除 `ipopt.linear_solver="ma57"`，未修改任何算法代码或模型。

---

## 3. G0-2 CASE 1 三轮运行结果

### 3.1 原始参数核对

从原 Notebook 读取并确认：`Ts=0.32 s`、`N=25`、`K_N=100`、仿真循环 `for k in range(1, K_N)` 共 **99 次更新**、`N_Car=6`、`index_EV=5`、`N_Lane=3`、`N_M=7`、`N_M_EV=3`、`K_sampling=30`、`epsilon=0.8`、车辆尺寸 `4.3 m × 1.8 m`、SV3（索引 3）从 `k>=3` 开始制动、EV 初速 `105 km/h`。原 Notebook 19 个单元在隔离 `workdir/` 中全部无异常执行。

### 3.2 三轮运行总览

| 运行 | run_id | 随机种子 | 19 单元 | 99 步记录 | 总墙钟耗时 | 通过 |
|---|---|---:|---|---:|---:|---|
| Run A（作者原样） | `run_A_author_original` | 未设置 | 是 | 99/99 | 127.692 s | 是 |
| Run B-1（固定种子） | `run_B_seed42_r1` | 42 | 是 | 99/99 | 125.262 s | 是 |
| Run B-2（固定种子复跑） | `run_B_seed42_r2` | 42 | 是 | 99/99 | 122.519 s | 是 |

- 每次运行均生成：`executed_notebook.ipynb`、`execution.log`、`solver_status.csv`、`timing.csv`、`outputs/`（7 个 `.npy` + `diagnostics_archive.pkl`）、`figures/`（4 个 PNG + `Movie.mp4`）、`manifest.json`、`environment.txt`、`source_hashes.txt`、`summary.md`。
- 完整性检查（三轮一致）：
  - 时间数组长度 100，范围 `0.0 .. 31.68 s`，步长 0.32 s；
  - `State_EV_LOC` 形状 `(8, 100)`，`State_SV4` 形状 `(6, 100)`；
  - 全部输出数组无 NaN/Inf；
  - `X_State` 长度 100（每步 6 辆车），`Control_EV` 长度 100（形状 `(3, 25)`）；
  - 模式概率 `MU` 长度 100，非负违规 0，归一化违规 0，None 计数 0；
  - 方差 `X_Var`/`Y_Var` 非负违规 0（有效数组分别检查 2144 个）；
  - 占用 `OCC_SV` 无效项 0（检查 426 个 4×26 数组；None 174 项为初始帧与未激活车辆，符合原始语义）；
  - `Movie.mp4` 均成功生成：Run A 646,089 bytes；Run B-1/B-2 593,497 bytes。

### 3.3 IPOPT 求解状态分布

三轮的调用总数与状态分布完全一致：

| 来源 | 调用次数 | 成功 | 非成功 |
|---|---:|---:|---:|
| `Initialization_EV` | 1 | 1 | 0 |
| `IAIMM_KF.ProjectSpeed` | 964 | 921 | 43 |
| `ISA_MPC.ProjectSpeed` | 201 | 201 | 0 |
| `ISA_MPC.MT_MPC` | 99 | 99 | 0 |
| **合计** | **1265** | **1222** | **43** |

- 非成功状态全部为 `Infeasible_Problem_Detected`，全部来自 `IAIMM_KF.ProjectSpeed` 的 QCQP 调用；无异常抛出（`error` 列为空），原代码未检查求解状态并继续使用 IPOPT 返回的最后迭代值。
- 非成功调用步号（三轮相同，共 42 个唯一步号）：`1–24, 26, 27, 29–35, 49–57`（其中某一步出现 2 次调用）。
- 该项作为原始实现观察项记录，**G0 未修改**，留待 G1 审查。

### 3.4 每步耗时统计（99 步，ms）

| 运行 | 总耗时 | 均值 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Run A | 20735.836 | 209.453 | 191.738 | 278.983 | 284.422 | 291.772 |
| Run B-1 | 17564.279 | 177.417 | 172.484 | 220.382 | 236.577 | 250.404 |
| Run B-2 | 18326.960 | 185.121 | 176.272 | 240.084 | 253.303 | 258.021 |

- 分项耗时（`Priority_Sort.Sort`、`IAIMM_KF.Final_Return`、`CAM.Final_Return`、`ISA_MPC.Final_Return`、`ISA_MPC.ProjectSpeed`/`MT_MPC` 求解调用）见各 run 的 `timing.csv`。

### 3.5 与原作者仓库 `.npy` 基线的量化对照

只读比较 7 个原始 `.npy`（Run A 与 Run B 结果分别对照）：

| 文件 | Run A MaxAbsDiff | Run A RMSE | Run B MaxAbsDiff | Run B RMSE | 车道匹配率 |
|---|---:|---:|---:|---:|---:|
| `t.npy` | 0.0 | 0.0 | 0.0 | 0.0 | — |
| `State_EV_LOC.npy` | 0.041192 | 0.007514 | 0.036315 | 0.007102 | — |
| `Ref_Speed_EV.npy` | 0.122314 | 0.024708 | 0.140807 | 0.030617 | — |
| `Ref_Lane_EV.npy` | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** |
| `Ref_Speed_SV4.npy` | 3.20e-14 | 7.46e-15 | 3.20e-14 | 7.46e-15 | — |
| `Ref_Lane_SV4.npy` | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** |
| `State_SV4.npy` | 3.41e-13 | 7.69e-14 | 3.41e-13 | 7.69e-14 | — |

- 所有数组形状与原始基线一致。
- 差异来源：
  1. **随机采样**：`IAIMM_KF.EstimateUncertainty` 使用全局 `np.random.randint` 从 `K_set_lon/K_set_lat` 抽样估计预测方差，Run A 未固定种子、Run B 固定 `seed=42`，导致 `X_Var/Y_Var`、占用边界及 EV 规划参考速度存在小幅差异；Run A 与 Run B 之间也因此存在差异（`State_EV_LOC` MaxAbsDiff 0.0258 m，`Ref_Speed_EV` 0.1501 m/s，MU 0.0055）。
  2. **线性求解器差异**：原 README 默认 MA57，本环境 MA57 不可用，按 README 回退到 MUMPS；两者数值迭代路径不同，可带来细微差异。
  3. 车道参考 `Ref_Lane_EV`/`Ref_Lane_SV4` 在全部 100 帧均与原始结果完全一致；SV4 参考速度与状态与原始结果差异在 `1e-13` 量级，说明主链路行为与原始基线高度一致。

### 3.6 Run B-1 vs Run B-2 固定种子可复现性结论

在 Cell 0 之前仅注入 `np.random.seed(42)` 的两次独立运行：

- 7 个输出 `.npy` **逐位完全一致**（`np.array_equal` 全 True，MaxAbsDiff 均为 0.0）；
- 10 个诊断变量（`MU`、`M`、`X_State`、`X_Pre`、`X_Var`、`Y_Var`、`OCC_SV`、`Control_EV`、`Prio_List`、`Ref_Speed_All`）**逐元素完全一致**（MaxAbsDiff 均为 0.0）；
- IPOPT 调用总数、来源分布、状态分布完全一致；
- 仅墙钟耗时因机器负载不同存在差异（属预期）。
- 结论：**在相同环境与固定 NumPy 种子下，原始 CASE 1 实现具备逐位可复现性**。

---

## 4. 原始实现观察记录（G0 仅记录、未修改，留待 G1 审查）

1. **采样索引上界遗漏最后一个样本**：`Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py` 第 421、434、449、461、476、488、503、515、530 行均使用 `np.random.randint(0, len(K_set_lon) - 1)`。NumPy 的 `high` 参数不包含在抽样范围内，因此索引 `len(K_set_lon)-1` 永远无法被抽到。`Model_Parameters.mat` 中各模式 `K_set_lon` 长度为 `522/218/233/447/648/899/462`（对应 `m0..m6`）。G0 未修改，留待 G1 审查确认影响。
2. **QCQP 不可行状态未被检查**：三轮运行中 `IAIMM_KF.ProjectSpeed` 均有 43 次 IPOPT 返回 `Infeasible_Problem_Detected`（共 42 个唯一步号），原代码未检查 `return_status/success`，继续使用求解器返回的最后迭代值。G0 仅记录调用序号、步号与状态，未修改。
3. **Headless Matplotlib 兼容**：原 Notebook Cell 2 含 `%matplotlib auto`，在无显示环境会因后端解析失败抛 `RuntimeError`。G0 仅在 IPython 启动层将 `auto` 映射为 `inline`（运行时 hook 中处理），并在 kernel 环境设置 `MPLBACKEND=Agg`；原 `main.ipynb` 未做任何修改，Cell 16 仍原样通过 `ffmpeg` 生成 `Movie.mp4`。
4. **`Function.stats()` 字段差异**：CasADi 3.8.2 的 `to_function` 结果 stats 不含 `t_wall_total`，耗时需外部测量；G0 已记录此事实。

---

## 5. G0 CASE 1 验收项逐条核对

- [x] `git status --short Implementation/` 为空；`git diff Implementation/` 为空。
- [x] 新建 Python 3.10.12 隔离环境 `/home/xfyai/miniforge3/envs/isa-mpc-py310`，依赖版本冻结并输出 `environment.txt`。
- [x] `python --version` 为 3.10.12；`numpy/scipy/matplotlib/casadi/skimage` 导入成功，`skimage 0.21.0`、`casadi 3.8.2`。
- [x] `Model_Parameters.mat` 可读取并打印结构。
- [x] MA57 测试结果（失败 `Invalid_Option`）与默认 MUMPS 5.8.2 测试结果均有原始日志。
- [x] 三轮运行 `run_A_author_original`、`run_B_seed42_r1`、`run_B_seed42_r2` 全部完成；19 个 Notebook 单元无异常；99 次状态更新全部记录；100 帧输出完整。
- [x] 每次运行均有 `manifest.json`、`environment.txt`、`source_hashes.txt`、`solver_status.csv`、`timing.csv`、`summary.md`、`executed_notebook.ipynb`、`outputs/`、`figures/`、`workdir/`。
- [x] 状态、轨迹、控制量无 NaN/Inf；`MU` 非负且归一化；`X_Var/Y_Var` 非负；`OCC_SV` 有效。
- [x] 与原始 7 个 `.npy` 完成只读量化对照（形状、最大绝对误差、RMSE、车道匹配率）。
- [x] Run B-1 vs Run B-2 固定种子一致性完成逐位比对。
- [x] `Movie.mp4` 在三次运行中均生成（存在性与大小已记录）。
- [x] 中文报告与各 run 中文 `summary.md` 已生成。
- [x] 原始实现观察项（采样上界、QCQP 不可行）明确标注「G0 仅记录、未修改，留待 G1 审查」。

---

## 6. 产物索引

- `reproduction/G0_baseline_source_hashes.txt`
- `reproduction/CASE_1/env_check.log`
- `reproduction/CASE_1/environment.txt`
- `reproduction/CASE_1/run_A_author_original/`
- `reproduction/CASE_1/run_B_seed42_r1/`
- `reproduction/CASE_1/run_B_seed42_r2/`
- `reproduction/CASE_1/comparison_summary.json`
- `reproduction/scripts/run_case1_g0.py`
- `reproduction/scripts/g0_runtime_hook.py`
- `reproduction/scripts/analyze_g0.py`
- `reproduction/scripts/env_check.py`
