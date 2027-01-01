# G0 原始 ISA-MPC / SC-MPC 代码复现总报告（CASE 1–4）

> 日期：2026-12-30  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 开发分支：`feat/isa-mpc-original-reproduction`  
> 原始算法代码基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`  
> 隔离运行环境：`/home/xfyai/miniforge3/envs/isa-mpc-py310`（Python 3.10.12，CasADi 3.8.2，IPOPT 3.14.19 / MUMPS 5.8.2，scikit-image 0.21.0）  
> **门禁裁决：G0 PASS（CASE 1–4 全部在原始源码零修改条件下独立复验通过，可正式进入 G1 只读数学审查）**

---

## 1. G0 基线与环境冻结摘要

1. **原始源码与数据零改动**：
   - 全程执行 `git diff 3c72e024..HEAD -- Implementation/` 输出 **0 行**；
   - CASE 1–4 全部 62 个核心源码、Notebook、`Model_Parameters.mat` 与原始 `.npy` 基线的 SHA256 与 Git blob SHA 已冻结于 [G0_baseline_source_hashes.txt](G0_baseline_source_hashes.txt)；
   - 全部 12 轮实验（4 个 CASE × 3 轮：Run A 作者原样 + Run B-1/B-2 `seed=42` 双次诊断）均在独立复制的 `workdir/` 副本中执行，从未写回或覆盖仓库原始 `.npy` / `Movie*.mp4`。
2. **Python 3.10.12 隔离环境与求解器配置**：
   - 精确版本：Python `3.10.12`（conda-forge）、`numpy 1.26.4`、`scipy 1.15.3`、`matplotlib 3.10.9`、`casadi 3.8.2`、`scikit-image 0.21.0`、`nbclient 0.11.0`、`ffmpeg 6.1.1`（见 [CASE_1/environment.txt](CASE_1/environment.txt) 与 [CASE_1/env_check.log](CASE_1/env_check.log)）。
   - **MA57 环境差异**：宿主机未安装 HSL/MA57，显式测试 `"ipopt.linear_solver": "ma57"` 返回 `Invalid_Option`。严格遵循原仓库 `README.md` 说明，通过无侵入运行时 hook 在 `casadi.Opti.solver` 层移除 `ma57` 选项，回退至 IPOPT 3.14.19 默认线性求解器 **MUMPS 5.8.2**，未修改任何原始 `.py` / `.ipynb` 源文件。
   - **Headless 绘图兼容**：原始 CASE 1–3 Cell 2 含 `%matplotlib auto`，仅在 IPython 启动层映射为 `inline` 并设 `MPLBACKEND=Agg`，原 Notebook 零修改，全部 18 段 `Movie*.mp4` 均由原 Cell 通过 `ffmpeg` 成功渲染。

---

## 2. CASE 1–4 横向复现结果总览

### 2.1 执行完整性、固定种子复现性与基线对照

| 实验 | 入口与定位 | 单元 / 报错 | 仿真步数 / 帧数 | 固定种子 B1 vs B2 | EV 车道匹配率（vs 原 `.npy`） | 关键数值差异摘要（vs 原 `.npy`） | 本地动画产物 | 分报告 |
|---|---|---:|---:|---|---:|---|---|---|
| **CASE 1** | `ISA_MPC.py` 主链路（`eps=0.8`） | 19 / 0 | 99 步 / 100 帧 | **逐字节一致**（7 `.npy` + pkl + mp4） | **1.00**（A & B） | `State_EV_LOC` Max 0.041 / RMSE 0.0075；`State_SV4` Max 3.4e-13 | 3 × `Movie.mp4` | [CASE 1 报告](G0_CASE1_REPRODUCTION_REPORT.md) |
| **CASE 2** | `SC_MPC.py` 场景对照（`K_SCMPC=15`） | 19 / 0 | 99 步 / 100 帧 | **逐字节一致**（4 `.npy` + pkl + mp4） | **1.00**（A & B） | `State_EV_LOC` Max 1.97 / RMSE 0.55；`Ref_Speed_EV` Max 10.08（场景采样随机性） | 3 × `Movie.mp4` | [CASE 2 报告](G0_CASE2_REPRODUCTION_REPORT.md) |
| **CASE 3** | 多 `epsilon`（0.1/0.4/1.0）+ `Driver_Model` | 24 / 0 | 99 步 / 100 帧 | **逐字节一致**（11 `.npy` + 3 mp4） | **1.00 / 1.00 / 1.00**（B1）；0.99 / 0.84 / 0.93（A） | B1 下 `Determini` Max 0.127；Run A 体现 `Driver_Model` 增益随机抽样敏感性 | 9 × `Movie_{1,2,3}.mp4` | [CASE 3 报告](G0_CASE3_REPRODUCTION_REPORT.md) |
| **CASE 4** | HighD 真实轨迹（`ID452..459`，两段式） | 25 / 0 | 27+27 步 / 28 帧 | **逐字节一致**（5 `.npy` + pkl + mp4） | **1.00**（A & B）；`State_SV` Max **0.0** | Run A `State_EV_LOC` Max 0.0080 / RMSE 0.0014；`Ref_Speed_EV` Max 0.255 | 3 × `Movie.mp4` | [CASE 4 报告](G0_CASE4_REPRODUCTION_REPORT.md) |

> 注：CASE 4 HighD 数据仅用于原始算法在真实交通轨迹上的离线预测与虚拟自车规划基线验证，**不代表半挂卡车实车验证**。CASE 3 中的 `epsilon` 按路线图 §3.5 明确界定为原算法占用等高线阈值参数，不提前解释为碰撞概率上界。

### 2.2 IPOPT 求解状态与每步实时性基准（Run A 作者原样，单位 ms）

| 实验 | 总调用次数 | EV 规划侧（`Init + ProjectSpeed + MT_MPC`） | SV 侧 `IAIMM_KF.ProjectSpeed` 不可行次数 | 均值（ms） | P50（ms） | P95（ms） | P99（ms） | Max（ms） |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **CASE 1** | 1,265 | **301 / 301 全部 `Solve_Succeeded`** | 43 / 964（`Infeasible_Problem_Detected`） | 209.5 | 191.7 | 279.0 | 284.4 | 291.8 |
| **CASE 2** | 1,262 | **298 / 298 全部 `Solve_Succeeded`** | 43 / 964（`Infeasible_Problem_Detected`） | 200.9 | 191.7 | 250.9 | 261.4 | 268.9 |
| **CASE 3** | 1,918（A）/ 1,880（B） | **941 / 941（A）与 902 / 902（B）全部 `Solve_Succeeded`** | 52 / 977–978（`Infeasible_Problem_Detected`） | 288.3 | 285.3 | 325.8 | 351.5 | 381.0 |
| **CASE 4 (6.1 预测段)** | 454 | — | 13（A）/ 14（B） / 454（`Infeasible_Problem_Detected`） | 145.2 | 140.3 | 174.9 | 189.1 | 191.7 |
| **CASE 4 (6.2 MPC 段)** | 82 | **82 / 82 全部 `Solve_Succeeded`** | 0 | 106.2 | 97.1 | 148.7 | 152.6 | 153.3 |

**关键性能与求解洞察**：
- 四个实验中，**自车（EV）MPC 求解链路 100% 返回 `Solve_Succeeded`**（累计超 1,600 次调用无一失败）；
- **全部非成功求解均集中在 `IAIMM_KF.ProjectSpeed` 的非凸 QCQP**（原代码未检查 `to_function` 返回状态）；
- 原始 Python + IPOPT/MUMPS 单步 P95 耗时在 **149–326 ms**（远超未来 L4 10 Hz / P95 ≤ 100 ms 实时目标），其中 CASE 2 SC-MPC 占用构造独占单步耗时约 52%（104–112 ms），CASE 3 中 `epsilon=0.1/0.4` 的 GMM 等高线构造单次约 55 ms（对比 `epsilon=1.0` 跳过 GMM 后的 35 ms）。这为后续 Layer 1/Layer 2 模块解耦与 C++17 工程化提供了真实量化基准。

---

## 3. G0 期间发现的原始实现观察项（全部只记录、未修改，移交 G1 审查）

| 编号 | 所在位置 | 现象与实证 | 移交 G1 审查重点 |
|---|---|---|---|
| **OBS-1** | CASE 1/2/3/4 `IAIMM_KF.py`（如 CASE 1 第 421–530 行共 9 处）、CASE 2 `SC_MPC.py:239,244`、CASE 3 `main.ipynb` Cell 12 | `np.random.randint(0, len(K_set) - 1)` 采样上界不包含 `len-1`，导致最后一个离线参数样本永远不可被抽到 | 统计偏差与采样接口规范化 |
| **OBS-2** | CASE 1/2/3/4 `IAIMM_KF.py` `construct_QCQP` / `ProjectSpeed` | 全部 4 个 CASE 中 `IAIMM_KF.ProjectSpeed` 反复出现 `Infeasible_Problem_Detected`（CASE 1/2: 43 次；CASE 3: 52 次；CASE 4: 13–14 次），原代码未检查 `stats()['success']`，静默使用最后迭代值 | 非凸 QCQP 可行性根因、初值/约束建模及显式失败处理 |
| **OBS-3** | CASE 2 `SC_MPC.py:146-153` | `temp_x_po/temp_y_po` 以 `np.ones(...)` 初始化；若均匀采样计数因模式概率浮点误差未填满全部 `K_SCMPC` 行，残余值 `1` 将混入 `np.min/np.max` 占用边界 | SC-MPC 场景采样边界安全性与初始化缺陷 |
| **OBS-4** | CASE 1/3/4 `ISA_MPC.py` `GMM_Model` | 多个分离多模态等值线最终压缩为单一轴对齐包围盒（`x_bar, y_bar, dx, dy`），损失多模态拓扑分离信息 | G1 数学审查与 Phase 2 多模态占用管（Occupancy Tube）升级依据 |
| **OBS-5** | CASE 4 `main.ipynb` Cell 20 & Cell 18 | Cell 20 循环变量为 `i`，但对 `Ref_Lane_SV_5[k]` / `Ref_Speed_SV_5[k]` 误用 Cell 18 残留的 `k=27`；Cell 18 中 `y_k = Y[k][car_index]` 误用 Cell 13 残留的 `car_index`（未传入 `MPC.Final_Return`） | 原始研究代码脚本缺陷记录 |
| **OBS-6** | CASE 4 `main.ipynb` Cell 16 & Cell 18 | 原地向 `Y[k]` 追加虚拟 EV 观测，且 `X_State_EV_LOC` 长度为 29（比输出 `K_N=28` 多 1 帧） | 数据契约与时间索引对齐规范化 |
| **OBS-7** | CASE 1–4 全部随机路径 | 未显式注入 RNG/seed（参数抽样、`Driver_Model` 增益抽样、HighD 观测噪声耦合于全局 `np.random`）；固定 `seed=42` 后全部 4 个 CASE 均可实现逐字节可复现 | G3/Phase 1 显式 RNG 注入与可复现评测规范 |

---

## 4. G0 总验收门禁核对（对照路线图 §4.3）

- [x] 环境与依赖版本冻结（Python 3.10.12，`environment.txt` 与 `env_check.log` 归档）；
- [x] IPOPT（3.14.19）与线性求解器配置确认（MA57 实测不可用，按 README 回退 MUMPS 5.8.2）；
- [x] CASE 1 完整复现并通过独立复验；
- [x] CASE 2 完整复现并通过独立复验；
- [x] CASE 3 三种 `epsilon`（0.1 / 0.4 / 1.0）配置完整复现并通过独立复验；
- [x] CASE 4（6.1 预测段 + 6.2 MPC 规划段）完整复现并通过独立复验；
- [x] 运行日志、执行 Notebook、输出、图件、CSV 与哈希归档完整；
- [x] 随机性与可复现性边界说明清楚（Run A 原样 vs Run B 固定种子双次逐字节一致）；
- [x] 仓库原始代码、输入和原始 `.npy` 结果零修改（`git diff 3c72e024..HEAD -- Implementation/` = 0）；
- [x] 全部非成功 IPOPT 状态与数值差异均已量化解释，未跳帧或隐藏异常。

**签收结论：G0 PASS。** 下一阶段正式进入 **G1 只读数学审查**，并在审查基础上冻结 **`Bayesian Interaction Prediction Core v0.1`** 技术设计规格。
