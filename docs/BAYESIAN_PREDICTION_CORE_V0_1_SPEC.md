# Bayesian Interaction Prediction Core `v0.1` 技术设计规格书

> 文档类型：核心算法与接口架构规格（Architect Design Freeze）  
> 日期：2027-01-01  
> 对应阶段：Phase 1 / G3–G4（`v0.1 — Bayesian Prediction Core`）  
> 依赖前置：G0 PASS（[G0_REPRODUCTION_SUMMARY_REPORT.md](../reproduction/G0_REPRODUCTION_SUMMARY_REPORT.md)）、G1 审查完成（[G1_ORIGINAL_ALGORITHM_MATHEMATICAL_REVIEW.md](G1_ORIGINAL_ALGORITHM_MATHEMATICAL_REVIEW.md)）、长期架构定位（[BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md](../BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md)）  
> 编写角色：Tech Lead（算法设计、数据契约、状态机与数学公式冻结）

---

## 1. `v0.1` 目标与范围边界

### 1.1 目标
交付一个**完全脱离原始 Notebook 与 Moving-Target MPC 优化器**、数学严谨、确定性可复现的独立多智能体预测库 `isa_mpc/`（Python 3.10.12 科学基线），实现：
1. 冻结 **Layer 1 ↔ Layer 2** 核心数据契约（`AgentState`、`AgentPrediction`、`SafetyOccupancy`）；
2. 实现**数学修正版 Bayesian IMM 多模态行为预测核心**（根除 G1 发现的 `G1-01` 协方差缩进、`G1-07` 似然下溢/非 Joseph 更新、`G1-10` 伪观测抵消等全部缺陷）；
3. 实现 **NN 主预测 Adapter + Bayesian IMM Fallback + Disagreement Monitor** 双通路状态机（**严禁直接平均 NN 与 IMM 轨迹**）；
4. 提供离线评测与概率校准套件（`minADE / minFDE / NLL / Brier / ECE / GT Coverage / False-safe`）及 4 组必做消融的统一接口（首版接入 HighD CASE 4 数据集 + 合成 OOD/分歧基准场景，为后续 HR / nuPlan 数据无缝预留适配器）。

### 1.2 明确不在 `v0.1` 范围内
- 不实现 49 t 半挂卡车动力学与动态扫掠包络（留待 `v0.2` / G6）；
- 不接入 Dynamic MINCO / OT-MPC / GaeaRT Safety Manager（留待 `v1.0` / G7）；
- 不训练新的神经网络预测模型（`v0.1` 只提供标准化 `NeuralPredictorAdapter` 协议与测试桩/离线 NN 输出回放适配）；
- 不修改 `Implementation/` 原始基线目录。

---

## 2. 核心数据契约（Data Contracts，先冻结再编码）

所有外部输入校验集中在入口边界（`validate()`）；内部算法函数假设输入已通过契约校验、保持纯逻辑无副作用。**强制显式指定时间戳、坐标系、单位与 RNG，禁止任何隐式全局常量或全局 `np.random`。**

```python
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional, Sequence
import numpy as np


class CoordinateFrame(str, Enum):
    MAP_ENU = "map_enu"          # 全局笛卡尔系 (x, y [m], yaw [rad])
    FRENET_ROAD = "frenet_road"  # 道路参考线系 (s, d [m])
    EGO_BODY = "ego_body"        # 自车后轴中心局部系


class BehaviorMode(str, Enum):
    LANE_KEEPING = "lane_keeping"
    LANE_CHANGE_LEFT = "lane_change_left"
    LANE_CHANGE_RIGHT = "lane_change_right"
    ACCELERATION = "acceleration"
    DECELERATION = "deceleration"
    YIELDING = "yielding"
    UNKNOWN_OOD = "unknown_ood"


class PredictionSource(str, Enum):
    NEURAL = "neural"
    BAYESIAN_IMM = "bayesian_imm"
    REACHABLE_FALLBACK = "reachable_fallback"


class PredictionStatus(str, Enum):
    OK = "ok"                              # NN 主预测正常，IMM 一致
    DEGRADED_FALLBACK = "degraded_fallback"# NN 缺失/异常/OOD，已切 IMM 主用
    DISAGREEMENT_DETECTED = "disagreement_detected"  # NN 与 IMM 显著分歧，输出并集/保守标记
    REACHABLE_ONLY = "reachable_only"      # NN 与 IMM 均不可用，退回可达集
    INVALID = "invalid"                    # 输入非法或已过期，禁止规划器消费


class CovarianceSemantics(str, Enum):
    POS_2D = "pos_2d"                      # (T, 2, 2): [x, y]
    KINEMATIC_4D = "kinematic_4d"          # (T, 4, 4): [x, y, vx, vy]
    FULL_STATE_6D = "full_state_6d"        # (T, 6, 6): [x, vx, ax, y, vy, ay]


class ConfidenceSemantics(str, Enum):
    UNCALIBRATED_SCORE = "uncalibrated_score"      # 未校准分数，禁止解释为碰撞概率
    PROBABILISTIC_CALIBRATED = "probabilistic_calibrated"  # 经验证校准的概率分布
    ROBUST_BOUND = "robust_bound"                  # 覆盖误差上界的鲁棒边界
    REACHABLE_UNION = "reachable_union"            # 运动学可达/并集保守包络


@dataclass(frozen=True)
class AgentState:
    agent_id: str
    agent_class: Literal["car", "truck", "bus", "vru", "unknown"]
    timestamp: float                  # 秒 (单调时钟或统一仿真时间)
    frame_id: int
    coordinate_frame: CoordinateFrame
    x: float                          # [m]
    y: float                          # [m]
    yaw: float                        # [rad]
    vx: float                         # [m/s] (对应 coordinate_frame)
    vy: float                         # [m/s]
    ax: float                         # [m/s^2]
    ay: float                         # [m/s^2]
    yaw_rate: float                   # [rad/s]
    length: float                     # [m], > 0
    width: float                      # [m], > 0
    lane_id: Optional[int] = None
    corridor_id: Optional[str] = None
    state_covariance: Optional[np.ndarray] = None  # 必须与 covariance_semantics 匹配且对称半正定
    covariance_semantics: CovarianceSemantics = CovarianceSemantics.FULL_STATE_6D


@dataclass(frozen=True)
class ModePrediction:
    mode_id: BehaviorMode
    probability: float                # [0, 1]，同一 AgentPrediction 内所有有效模式和为 1
    trajectory: np.ndarray            # shape (T, 6): [x, vx, ax, y, vy, ay]，T = len(time_grid)
    covariance: np.ndarray            # shape (T, D, D)，D 由 covariance_semantics 唯一决定
    covariance_semantics: CovarianceSemantics
    validity: bool = True
    is_calibrated: bool = False       # 明确标识是否经过离线概率校准


@dataclass(frozen=True)
class DisagreementMetrics:
    mode_js_divergence: float         # NN 与 IMM 行为分布 JS 散度 [0, ln 2]
    min_traj_l2_m: float              # 最优配对模式间最大时域 L2 偏差 [m]
    mahalanobis_distance: float       # 均方/峰值马氏距离
    triggered: bool
    reason: str = ""


@dataclass(frozen=True)
class AgentPrediction:
    agent_id: str
    prediction_timestamp: float       # 预测生成时刻 [s]
    valid_until_timestamp: float      # 有效期截止时刻 [s]（严禁消费过期预测）
    time_grid: np.ndarray             # shape (T,), 相对 prediction_timestamp 的递增秒数 [0, dt, ...]
    coordinate_frame: CoordinateFrame
    prediction_source: PredictionSource
    prediction_status: PredictionStatus
    confidence_semantics: ConfidenceSemantics
    modes: tuple[ModePrediction, ...] # 保留多模态独立结构，禁止轨迹直接平均
    disagreement: Optional[DisagreementMetrics] = None
    auxiliary_imm_modes: tuple[ModePrediction, ...] = ()  # 分歧时保留 IMM 独立模式供 Layer 2 取风险并集
    failure_reason: str = ""


@dataclass(frozen=True)
class SafetyOccupancy:
    """Layer 1 -> Layer 2 预留冻结契约（v0.1 定义与单测契约，v0.2 全面实现多模态管与卡车包络）"""
    agent_id: str
    timestamp: float
    valid_until_timestamp: float
    time_grid: np.ndarray             # shape (T,)
    coordinate_frame: CoordinateFrame
    mode_id: BehaviorMode
    mode_probability: float
    prediction_source: PredictionSource
    occupancy_polygons: tuple[np.ndarray, ...]  # T 个 (V_t, 2) 凸/有向多边形顶点 [m]
    uncertainty_margin_m: dict[str, float]      # 可追溯膨胀源: {"prediction", "localization", "model"}
    confidence_semantics: ConfidenceSemantics
    validity: bool = True
```

### 契约不变量（边界 `validate()` 强制检查）
1. 所有数值必须有限（无 `NaN`/`Inf`）；`length > 0, width > 0`；`valid_until_timestamp > prediction_timestamp`；
2. `time_grid` 严格递增且长度 $T \ge 2$；每个 `ModePrediction` 的 `trajectory.shape == (T, 6)`，`covariance` 维度与 `covariance_semantics` 严格一致且对称半正定；
3. 当 `prediction_status != INVALID` 时，`modes` 非空，所有 `probability >= 0` 且 $|\sum_m p_m - 1| \le 10^{-6}$；
4. 若未完成离线校准，`is_calibrated=False` 且 `confidence_semantics=UNCALIBRATED_SCORE`，下游禁止按概率型机会约束消费。

---

## 3. Bayesian IMM 核心数学定义（彻底修正 G1 缺陷）

### 3.1 扩展行为模式集合（6 正常模式 + 1 OOD 模式）
每辆周围车辆维护 6 维状态 $x = [p_x, v_x, a_x, p_y, v_y, a_y]^\top$，在道路参考系/局部车道系下定义 7 个离散行为模式 $\mathcal{M}$：

| `BehaviorMode` | 纵向动力学参考 | 横向动力学参考 | 过程噪声特征 |
|---|---|---|---|
| `LANE_KEEPING` | 保持当前巡航/限速 $v_{\text{ref}}$ | 跟踪当前车道中心 $y_{\text{cur}}$ | 低横向噪声 |
| `LANE_CHANGE_LEFT` | 保持/微调速度 | 跟踪左侧目标车道中心 $y_{\text{left}}$ | 变道横向/航向耦合噪声 |
| `LANE_CHANGE_RIGHT` | 保持/微调速度 | 跟踪右侧目标车道中心 $y_{\text{right}}$ | 变道横向/航向耦合噪声 |
| `ACCELERATION` | 目标正向加速度 $a_{\text{ref}} > 0$ | 跟踪当前车道中心 | 中等纵向噪声 |
| `DECELERATION` | 目标减速度 $a_{\text{ref}} < 0$（制动/跟停） | 跟踪当前车道中心 | 中高纵向噪声 |
| `YIELDING` | 安全时距减速让行（可消费显式他车/自车参考） | 跟踪当前车道中心或轻微避让偏移 | 中等纵横向噪声 |
| `UNKNOWN_OOD` | 弱先验恒速/恒加速随机游走 | 弱先验横向随机游走 | **高过程噪声 $Q_{\text{OOD}} \gg Q_{\text{nom}}$**（吸收模型失配与异常机动） |

> 兼容说明：针对 G0 HighD / CASE 1 对照，提供 `LegacySevenModePreset`（加载 `Model_Parameters.mat` 的 7 组标定增益，但使用修正后的 IMM 方程与 `randint(0, len)` 抽样）作为 `Bayesian IMM` 科学对照基线，确保可与原始 `IAIMM_KF` 公平消融。

### 3.2 修正后的标准 IMM 递推方程（每步 $k$）

1. **全连通转移矩阵 $\Pi$**：行随机矩阵 $\Pi_{ji} = P(m_k = i \mid m_{k-1} = j)$，任意拓扑下严格满足 $\sum_i \Pi_{ji} = 1$ 且含极小转移底噪 $\pi_{\min} > 0$（如 $10^{-3}$），杜绝“跨车道跳转全零矩阵”崩溃（根除 `G1-07`）。
2. **先验混合概率与状态/协方差混合（根除 `G1-01`）**：
   $$c_i = \sum_j \Pi_{ji} \mu_{k-1}^{(j)}, \qquad \mu_{k-1}^{(j|i)} = \frac{\Pi_{ji}\mu_{k-1}^{(j)}}{c_i}$$
   $$\bar{x}_{k-1}^{(i)} = \sum_j \mu_{k-1}^{(j|i)} \hat{x}_{k-1}^{(j)}, \qquad \bar{P}_{k-1}^{(i)} = \sum_j \mu_{k-1}^{(j|i)} \Big( P_{k-1}^{(j)} + (\bar{x}_{k-1}^{(i)} - \hat{x}_{k-1}^{(j)})(\bar{x}_{k-1}^{(i)} - \hat{x}_{k-1}^{(j)})^\top \Big)$$
   （严格在 `for j` 循环**外部**追加单个 $\bar{P}_{k-1}^{(i)}$，并强制对称化 $\tfrac{1}{2}(\bar{P}+\bar{P}^\top)$。）
3. **模式条件卡尔曼滤波（Joseph 稳定形式，根除 `G1-07`）**：
   $$\hat{x}_{k|k-1}^{(i)} = F_i \bar{x}_{k-1}^{(i)} + E_i, \qquad P_{k|k-1}^{(i)} = F_i \bar{P}_{k-1}^{(i)} F_i^\top + Q_i$$
   $$\tilde{y}_k^{(i)} = z_k - H \hat{x}_{k|k-1}^{(i)}, \qquad S_k^{(i)} = H P_{k|k-1}^{(i)} H^\top + R_k$$
   $$K_k^{(i)} = P_{k|k-1}^{(i)} H^\top (S_k^{(i)})^{-1}, \qquad \hat{x}_{k|k}^{(i)} = \hat{x}_{k|k-1}^{(i)} + K_k^{(i)} \tilde{y}_k^{(i)}$$
   $$P_{k|k}^{(i)} = (I - K_k^{(i)} H) P_{k|k-1}^{(i)} (I - K_k^{(i)} H)^\top + K_k^{(i)} R_k K_k^{(i)\top}$$
   使用 Cholesky 分解求解 $(S_k^{(i)})^{-1}$ 与 $\log\det S_k^{(i)}$（病态时加 $\epsilon_S I$ 正则化），禁止直接 `np.linalg.pinv` + `np.linalg.det`。
4. **Log-Domain 贝叶斯模式更新与温度校准（根除 `G1-07` & `G1-10`）**：
   $$\log \Lambda_k^{(i)} = -\frac{1}{2}\Big( d_z \log(2\pi) + \log\det S_k^{(i)} + \tilde{y}_k^{(i)\top} (S_k^{(i)})^{-1} \tilde{y}_k^{(i)} \Big)$$
   $$\log \tilde{\mu}_k^{(i)} = \log c_i + \frac{1}{\tau}\log \Lambda_k^{(i)} - \beta_{\text{prior}} \cdot \phi_{\text{cost}}(i), \qquad \mu_k^{(i)} = \text{softmax}(\log \tilde{\mu}_k)_i$$
   - 默认 $\beta_{\text{prior}} = 0$（纯粹贝叶斯观测后验，不再混入抵消式的 `ActPse` 伪观测）；若启用先验合理性代价项，显式通过独立配置参数 $\beta_{\text{prior}}$ 传入并做消融对比；
   - 温度系数 $\tau > 0$（默认 $1.0$）支持基于验证集最小化 NLL / ECE 进行离线温度缩放校准，校准后方允许设置 `is_calibrated = True`。
5. **多步时域预测与解析协方差传播**：
   - 每个激活模式 $i$ 独立前向传播均值与完整 $6\times 6$ 协方差（包含 $x\text{–}y$ 交叉项，不再丢弃非对角块）：
     $$\hat{x}_{k+h|k}^{(i)} = F_i \hat{x}_{k+h-1|k}^{(i)} + E_i, \qquad P_{k+h|k}^{(i)} = F_i P_{k+h-1|k}^{(i)} F_i^\top + Q_{\text{pred}, i}$$
   - 参数不确定性（可选叠加）：保留显式 `np.random.Generator` 注入的修正版参数采样器（`rng.integers(0, len(K_set))` 根除 `G1-03`），计算无偏样本协方差（`ddof=1`），包含完整的 $(x, y)$ 2×2 协方差而非仅对角项。

---

## 4. NN 主预测 + Bayesian IMM 双通路状态机

```mermaid
stateDiagram-v2
    [*] --> ValidateInput
    ValidateInput --> INVALID : 输入过期/非有限/契约校验失败
    ValidateInput --> RunBoth : 输入合法
    RunBoth --> CheckNN : 并行运行 NN Adapter 与 Bayesian IMM

    CheckNN --> FallbackIMM : NN 缺失 / 超时 / 非有限 / OOD 告警
    CheckNN --> CheckDisagreement : NN 有效且通过质量检查

    FallbackIMM --> DEGRADED_FALLBACK : IMM 健康 (OOD 概率 < 阈值)
    FallbackIMM --> REACHABLE_ONLY : IMM 也失效或 OOD 主导

    CheckDisagreement --> OK : NN 与 IMM 一致 (JS <= tau_js 且 L2 <= tau_l2)
    CheckDisagreement --> DISAGREEMENT_DETECTED : 显著分歧 (JS > tau_js 或 L2 > tau_l2 或马氏超限)
```

### 双通路仲裁硬规则（禁止破坏）
1. **严禁轨迹平均**：在 `DISAGREEMENT_DETECTED` 状态下，主 `modes` 保留 NN 模式，同时将 IMM 独立模式完整写入 `auxiliary_imm_modes`，设置 `confidence_semantics = REACHABLE_UNION`，供 Layer 2 构造风险占用并集，**绝不把 NN 与 IMM 轨迹加权平均为单一中间轨迹**。
2. **输入质量与时效门禁**：若 `now > valid_until_timestamp` 或观测缺失超过容忍窗口，直接返回 `PredictionStatus.INVALID`，下游规划器必须触发确定性降级而非继续消费过期预测。
3. **双失效兜底**：当 NN 失效且 IMM 的 `UNKNOWN_OOD` 后验概率超过阈值（如 $p_{\text{OOD}} > 0.6$）或数值异常时，切至 `REACHABLE_ONLY`（受限纵/横向加减速可达集），输出保守包络。

---

## 5. 模块边界、公共 API 与文件落点（Architect Blueprint）

```text
isa_mpc/
├── __init__.py
├── interfaces/
│   ├── __init__.py
│   ├── contracts.py           # AgentState, ModePrediction, AgentPrediction, SafetyOccupancy, Enums + validate()
│   └── config.py              # IMMConfig, DisagreementConfig, CalibrationConfig, ReachableConfig
├── prediction/
│   ├── __init__.py
│   ├── dynamics.py            # 6D 线性/切换行为子模型 (LK/LC_L/LC_R/Accel/Decel/Yield/OOD + LegacyPreset)
│   ├── imm_filter.py          # BayesianIMMFilter (log-domain, Joseph KF, 修正协方差混合, 多步协方差传播)
│   ├── neural_adapter.py      # NeuralPredictorProtocol, ReplayNeuralAdapter, InputQualityChecker
│   ├── disagreement.py        # DisagreementMonitor (JS 散度, 轨迹 L2, 马氏距离)
│   ├── reachable_fallback.py  # KinematicReachableFallback (双失效保守包络)
│   └── dual_path_engine.py    # DualPathPredictionEngine (统一调度 NN + IMM + Monitor + Fallback)
├── uncertainty/
│   ├── __init__.py
│   ├── parameter_sampling.py  # 修正上界 + 显式 Generator RNG 的无偏 2D 协方差参数采样器
│   └── calibration.py         # TemperatureScaler, NLL, BrierScore, ECE, GT Coverage, False-safe 评测
├── eval/
│   ├── __init__.py
│   ├── highd_loader.py        # 只读加载 CASE 4 ID452..459 HighD 轨迹作为标准回归基准
│   ├── synthetic_scenarios.py # 合成多模态切入/急刹/NN故障/NN-IMM分歧场景生成器
│   └── ablation_runner.py     # 运行 4 组必做消融并输出 JSON + Markdown 评测报告
└── tests/
    ├── test_contracts.py          # 契约校验、非法/过期输入拦截、协方差维度语义
    ├── test_imm_math.py           # IMM 混合均值/协方差（回归 G1-01）、Joseph 半正定、log-domain 抗下溢
    ├── test_parameter_sampling.py # 显式 RNG 逐位复现、全范围采样（回归 G1-03）、无偏协方差
    ├── test_dual_path_engine.py   # 全状态机路径（OK / Fallback / Disagreement / Reachable / Invalid）
    └── test_ablation_highd.py     # HighD 离线回归 + 4 组消融端到端冒烟验证
```

### 核心公共类签名

```python
class BayesianIMMFilter:
    def __init__(self, config: IMMConfig, rng: Optional[np.random.Generator] = None) -> None: ...
    def initialize(self, state: AgentState) -> None: ...
    def update_and_predict(
        self,
        state: AgentState,
        ego_plan: Optional[np.ndarray] = None,   # 为 Phase 2 L2 条件响应预留可选接口
    ) -> AgentPrediction: ...

class NeuralPredictorProtocol(Protocol):
    def predict(self, state: AgentState, history: Sequence[AgentState]) -> Optional[AgentPrediction]: ...

class DisagreementMonitor:
    def __init__(self, config: DisagreementConfig) -> None: ...
    def evaluate(self, nn_pred: AgentPrediction, imm_pred: AgentPrediction) -> DisagreementMetrics: ...

class DualPathPredictionEngine:
    def __init__(
        self,
        imm_filter: BayesianIMMFilter,
        nn_adapter: Optional[NeuralPredictorProtocol],
        monitor: DisagreementMonitor,
        reachable: KinematicReachableFallback,
    ) -> None: ...
    def step(self, state: AgentState, history: Sequence[AgentState], now: float) -> AgentPrediction: ...
```

---

## 6. `v0.1` 评测体系与四组必做消融

### 6.1 核心评测指标（统一由 `isa_mpc/uncertainty/calibration.py` 输出）
| 评价维度 | 指标 | 说明 |
|---|---|---|
| **预测精度** | `minADE`, `minFDE`, `MAP_ADE`, `MAP_FDE` | 分预测时域（1s / 2s / 3s / 5s）报告 |
| **概率质量** | `NLL`（2D 混合高斯负对数似然） | 惩罚过度自信的错误预测 |
| **概率校准** | `Brier Score`, `ECE`（Expected Calibration Error） | 对比校准前 vs 温度缩放校准后 |
| **安全覆盖** | `GT Coverage @ 95%`, **`False-safe Rate`** | 真实轨迹落出预测安全包络的比例（高风险场景核心指标） |
| **鲁棒性** | `Disagreement Detection Rate`, `Fallback Trigger Precision/Recall` | 注入 NN 丢帧/发散/错判变道故障时检验 |
| **性能** | 单 Agent 单步 P50 / P95 / P99 / Max（ms） | 明确 Python 基线耗时，为未来 C++17 划定优化目标 |

### 6.2 四组必做消融（`ablation_runner.py` 一键输出对照表）
1. **`NN Only`**（含正常输入与注入 OOD/错判故障）
2. **`Bayesian IMM Only`**（对比 `LegacySevenModePreset` 修复前后 vs 新 7-Mode IMM）
3. **`NN + IMM Fallback`**（验证 NN 故障/OOD 时无缝接管与 False-safe 下降）
4. **`NN + IMM + Conservative Reachability`**（验证分歧时取风险并集、双失效切可达集的安全兜底价值）

---

## 7. `v0.1` 实施与验收门禁（Wave 4 预排期）

遵循 Tech Lead 铁律：**`isa_mpc/` 核心算法设计与代码撰写由 Tech Lead（AGY）亲自完成**；宿主机 `pytest` 全量执行、HighD/合成基准消融跑测与性能剖析可由宿主机验证任务执行并经 `acceptance-gate` 独立复验。

**`v0.1` 签收门禁**：
- [ ] `Implementation/` 原始基线保持零改动；
- [ ] `pytest isa_mpc/tests/` 100% 通过（覆盖 `G1-01`、`G1-03`、`G1-07`、状态机全部 5 个状态、固定 RNG 逐位复现）；
- [ ] HighD（`ID452..459`）与合成故障场景下完成全部 4 组消融实验，产出中文 `v0.1` 评测与校准报告；
- [ ] 证实 `NN + IMM Fallback` 与 `NN + IMM + Conservative Reachability` 在故障/分歧场景下显著降低 `False-safe Rate` 且无未捕获异常或过期预测透传。
