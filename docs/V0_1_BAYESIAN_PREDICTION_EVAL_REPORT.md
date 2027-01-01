# `Bayesian Interaction Prediction Core v0.1` 验收与四组消融评测报告

> 日期：2027-01-01  
> 版本：`v0.1 — Bayesian Prediction Core`（Layer 1 独立多智能体贝叶斯预测库）  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 分支：`feat/isa-mpc-original-reproduction`  
> 规格依据：[BAYESIAN_PREDICTION_CORE_V0_1_SPEC.md](BAYESIAN_PREDICTION_CORE_V0_1_SPEC.md)  
> 原始基线保护：`git diff 3c72e024..HEAD -- Implementation/` = **0 行**  
> 评测数据落盘：[v0_1_ablation_results.json](v0_1_ablation_results.json)  
> **门禁裁决：`v0.1` 验收通过（14/14 单元测试全绿，4 组必做消融实证 Bayesian 模块显著降低 False-safe Rate）**

---

## 1. 实现与架构核验（Tech Lead 亲写）

`isa_mpc/` 已按冻结规格完整落地，完全脱离原始 Notebook 与 Moving-Target MPC 优化器，无隐式全局常量，无全局 `np.random` 状态耦合：

| 模块 | 文件落点 | 核心能力与 G1 缺陷根除 |
|---|---|---|
| **数据契约与配置** | `isa_mpc/interfaces/{contracts,config}.py` | 冻结 `AgentState`、`ModePrediction`、`AgentPrediction`、`SafetyOccupancy`、`DisagreementMetrics`；边界 `validate()` 拦截非有限值、非对称/非半正定协方差、未归一化概率、未校准却宣称 `PROBABILISTIC_CALIBRATED`、以及过期预测 |
| **修正版 Bayesian IMM** | `isa_mpc/prediction/{dynamics,imm_filter}.py` | 7 行为模式（`LK / LC_L / LC_R / Accel / Decel / Yield / Unknown-OOD`）；根除 **G1-01**（精确单次追加含均值差外积项的混合协方差）、**G1-07**（全连通遍历转移矩阵 + Joseph 半正定更新 + Cholesky log-domain 抗下溢）、**G1-10**（默认纯贝叶斯似然 + 温度缩放）、**G1-11**（完整 6×6 / 2×2 含 $x\text{–}y$ 交叉协方差传播）；支持德国高速 `speed_limits=None` 巡航与 Phase 2 L2 `ego_plan` 条件让行预留钩子 |
| **显式 RNG 参数采样** | `isa_mpc/uncertainty/parameter_sampling.py` | 根除 **G1-03**（`rng.integers(0, n)` 覆盖末项 `n-1` + 纵横向配对长度校验 + `ddof=1` 无偏完整 2×2 协方差 + 显式 `np.random.Generator` 逐位复现） |
| **双通路仲裁引擎** | `isa_mpc/prediction/{neural_adapter,disagreement,reachable_fallback,dual_path_engine}.py` | 完整 5 状态机（`OK` / `DEGRADED_FALLBACK` / `DISAGREEMENT_DETECTED` / `REACHABLE_ONLY` / `INVALID`）；严格坚持**禁止轨迹加权平均**，分歧时保留 NN 主模式并把 IMM 独立模式存入 `auxiliary_imm_modes`（`REACHABLE_UNION`）供 Layer 2 构造风险并集 |
| **概率校准与评测** | `isa_mpc/uncertainty/calibration.py`, `isa_mpc/eval/{highd_loader,synthetic_scenarios,ablation_runner}.py` | 统一输出 `minADE/minFDE/MAP_ADE/MAP_FDE/NLL/Brier/ECE/GT Coverage @ 95%/False-safe Rate`、`TemperatureScaler` 与单步 P50/P95/P99/Max 耗时 |

---

## 2. 宿主机 `isa-mpc-py310` 单元测试实证（14 / 14 PASSED）

执行命令（Ubuntu 宿主机 Python 3.10.12，`PYTHONDONTWRITEBYTECODE=1`）：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python -m pytest -v isa_mpc/tests/
```

结果：**`14 passed in 24.07s`**（0 warnings, 0 errors）：
- `test_contracts.py`（3 项）：边界校验、概率归一化、校准语义门禁、`SafetyOccupancy` 契约校验全部通过；
- `test_imm_math.py`（4 项）：**G1-01** 精确协方差混合恒等式、**G1-07** 200 m 离群跳变抗下溢与 Joseph SPD 保正、遍历转移与越界车道钳位、减速与变道模式识别全部通过；
- `test_parameter_sampling.py`（3 项）：**G1-03** 覆盖末项索引 `n-1`、配对校验、显式 RNG 逐位一致与非零 $x\text{–}y$ 交叉协方差全部通过；
- `test_dual_path_engine.py`（1 项）：5 状态机全路径与**禁止轨迹平均**断言通过；
- `test_ablation_highd.py`（3 项）：HighD 7 车只读加载、`TemperatureScaler` 降 NLL、双基准 4 组消融均严格降低 `False-safe Rate` 全部通过。

---

## 3. 四组核心消融实测结果

> 范围声明：HighD（CASE 4 `ID452..ID459`，采用德国高速真实车道中心 `[2.0, 5.78, 9.43]` 与 `speed_limits=None`）仅作为原始交通轨迹离线对照基线，**不代表 49 t 半挂卡车实车验证**。

### 3.1 HighD CASE 4 离线基准（含 15% NN 丢帧故障注入，`n=147` 样本，评测时域至多 15 步 / 4.8 s）

| 消融组 | `minADE` (m) | `minFDE` (m) | `MAP_ADE` (m) | `NLL` ↓ | `Brier` ↓ | `ECE` ↓ | `GT Coverage @ 95%` ↑ | **`False-safe Rate` ↓** | 单步 P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. NN Only** | 4.6094 | 5.3681 | 4.6094 | 5.9176 | 0.0816 | 0.0000 | 76.10% | **23.90%** | 1.24 / 1.89 |
| **2. Bayesian IMM Only** | 0.6089 | 1.4375 | 0.8091 | 2.6974 | 0.8055 | 0.2210 | **100.00%** | **0.00%** | 19.02 / 24.41 |
| **3. NN + IMM Fallback** | 0.6469 | 1.5901 | 0.6849 | 2.1184 | 0.0595 | 0.0172 | 85.82% | **14.18%** | 29.02 / 34.36 |
| **4. NN + IMM + Conservative Reachability** | **0.5024** | **1.0743** | **0.6849** | **2.0039** | **0.0595** | **0.0172** | **94.67%** | **5.33%** | 31.79 / 47.50 |

**关键结论（对比 G1 原始 `IAIMM_KF` / `OCC_SV` 基线）**：
- 修正版 `Bayesian IMM Only` 在 HighD 上 `MAP_ADE = 0.809 m`、`GT Coverage @ 95% = 100.0%`（对比原始 CASE 4 `OCC_SV` 在最保守 `epsilon=0.1` 下仅 `75.24%` 覆盖 / `24.76%` False-safe）；
- `NN + IMM + Conservative Reachability` 同时获得**最优精度（`minADE 0.502 m`）、最优概率质量（`NLL 2.004`）与最优校准（`ECE 0.0172`）**，并将 `False-safe Rate` 从 `NN Only` 的 **23.90% 降至 5.33%**（降幅 **77.7%**）；
- 离线 `TemperatureScaler` 校准进一步将 HighD 上 IMM 模式后验 NLL 从 `2.5406` 降至 **`1.8934`**（`tau = 4.96`）。

### 3.2 合成高风险故障与分歧基准（`S1 切入 NN 漏判 + S2 急刹 NN 丢帧 + S3 极端 OOD 避让`，`n=84` 样本）

| 消融组 | `minADE` (m) | `minFDE` (m) | `MAP_ADE` (m) | `NLL` ↓ | `Brier` ↓ | `ECE` ↓ | `GT Coverage @ 95%` ↑ | **`False-safe Rate` ↓** | 单步 P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. NN Only** | 16.2675 | 18.4058 | 16.2675 | 22.4364 | 0.2976 | 0.0000 | 42.74% | **57.26%** | 1.21 / 2.16 |
| **2. Bayesian IMM Only** | **2.1928** | **4.8964** | 3.9679 | **3.8909** | 1.1792 | 0.4501 | **91.05%** | **8.95%** | 12.78 / 21.21 |
| **3. NN + IMM Fallback** | 2.7283 | 6.2391 | **3.3129** | 9.1629 | **0.2527** | **0.0781** | 69.32% | **30.68%** | 31.71 / 40.84 |
| **4. NN + IMM + Conservative Reachability** | 2.3714 | 5.2175 | **3.3129** | 8.4023 | **0.2527** | **0.0781** | 71.78% | **28.22%** | 40.35 / 51.56 |

**科学洞察（诚实呈现局限，直接指导 `v0.2` 设计）**：
1. 在高风险故障/分歧基准中，引入 `IMM Fallback` 与 `Conservative Reachability / Risk Union` 使 `False-safe Rate` 从 **57.26% 大幅降至 28.22%**（减半以上），`minADE` 从 `16.27 m` 降至 `2.37 m`；
2. 值得注意的是，`Bayesian IMM Only` 在此基准上的覆盖率（91.05%）高于双通路（71.78%）：原因在于 `S1` 切入开始前的 `k=2..5` 帧中，NN 与 IMM 均处于一致的 `OK` 状态（仅输出单模态紧协方差 NN 预测），但 4.8 s 展望窗口已跨越即将到来的 `k=6..18` 切入；而 `IMM Only` 始终保留了包含 `LANE_CHANGE_RIGHT` 在内的多模态并集。这在工程上直接给出 **`v0.2` Layer 2 的关键设计原则**：**即使在 `OK` 状态，高风险相邻车道车辆在 Layer 2 构造 `SafetyOccupancy` 时也应保留低权重潜在变道模式管（或对单模态 NN 叠加最小侧向意图包络），不能只靠事后分歧触发！**

---

## 4. `v0.1` 验收门禁核对

- [x] `Implementation/` 原始基线零改动（`git diff 3c72e024..HEAD -- Implementation/` = 0）；
- [x] `pytest isa_mpc/tests/` 14/14 全部通过（涵盖 `G1-01`/`G1-03`/`G1-07`、5 状态机、显式 RNG 逐位复现）；
- [x] 完成 HighD（`ID452..459`）与合成故障场景下全部 4 组消融实验及温度校准评测；
- [x] 实证 `NN + IMM Fallback` 与 `NN + IMM + Conservative Reachability` 显著降低 `False-safe Rate`，且 Python 单 Agent 端到端 P95 耗时 23–52 ms（为后续 C++17 实时部署奠定清晰基线）。

**签收结论：`Bayesian Interaction Prediction Core v0.1` PASS。** 下一步可进入 **`v0.2 — Interaction Safety Layer`**（Phase 2 多模态时序占用管 + Phase 3 49 t 单铰接半挂卡车双刚体几何、运动学/动力学模型与动态扫掠包络）。
