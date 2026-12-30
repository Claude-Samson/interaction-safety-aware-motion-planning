# 面向 L4 半挂卡车的 Bayesian Interaction Prediction & Safety Constraint Framework 长期架构定位与演进路线

> 文档类型：长期技术架构定位 / Long-Term Architecture & Release Strategy  
> 建立日期：2026-12-30  
> 开发分支：`feat/isa-mpc-original-reproduction`  
> 前置基线：[ORIGINAL_REPRODUCTION_AND_TRUCK_DEVELOPMENT_ROADMAP.md](ORIGINAL_REPRODUCTION_AND_TRUCK_DEVELOPMENT_ROADMAP.md)（G0 CASE 1–4 已签收 PASS，见 [reproduction/G0_REPRODUCTION_SUMMARY_REPORT.md](reproduction/G0_REPRODUCTION_SUMMARY_REPORT.md)）  
> 上位背景：[TRUCK_ADAPTATION_AND_DEVELOPMENT_PLAN.md](TRUCK_ADAPTATION_AND_DEVELOPMENT_PLAN.md)

---

## 1. 核心定位决策

本仓库的最终目标**不是**把原始 ISA-MPC 发展成一个更复杂的乘用车端到端主规划器，而是将其提炼并演进为面向 L4 半挂卡车自动驾驶的：

> **Bayesian Interaction Prediction & Safety Constraint Framework（贝叶斯交互预测与安全约束框架）**

原仓库真正具备长期复用价值的核心思想有三点：
1. **以 Bayesian 方法维护周围车辆的行为信念**，而非盲信神经网络的单条/黑盒预测轨迹；
2. **以多模态时序占用表达预测不确定性**，而非把所有潜在行为压成一个确定性障碍物；
3. **将多模态他车预测转化为考虑 49 t 单铰接半挂卡车完整车身包络的动态安全约束**，无缝服务于现有规划体系（Dynamic MINCO、OT-MPC、GaeaRT Safety Manager）。

原始 Moving-Target MPC 仅保留作为算法对照与研究基准，**不作为第三套主规划器接入实车栈**。

---

## 2. 三层解耦架构

系统严格划分为三个独立层次，通过显式数据契约解耦：

```mermaid
flowchart TD
    P["Perception / Tracking"] --> L1
    subgraph L1["Layer 1 · Prediction: Bayesian Multi-agent Behavior Prediction"]
        NN["Neural Predictor (主预测)"]
        IMM["Bayesian IMM (多模态模式信念 & 不确定性)"]
        MON["OOD / Disagreement Monitor & Calibration"]
        NN --> MON
        IMM --> MON
    end
    MON -->|"AgentPrediction 契约"| L2
    subgraph L2["Layer 2 · Safety Representation: Interaction-aware Occupancy & Safety"]
        OCC["Multi-modal Temporal Occupancy Tube"]
        INT["Multi-agent Interaction Constraints & Dynamic Safe Margin"]
        TRUCK["49t Articulated Truck Swept Envelope (Tractor + Trailer)"]
        OCC --> INT
        TRUCK --> INT
    end
    INT -->|"SafetyOccupancy & Constraint 契约"| L3
    subgraph L3["Layer 3 · Planning Integration: Truck-aware Motion Planning Interface"]
        MINCO["Dynamic MINCO (主轨迹生成)"]
        OTMPC["OT-MPC (安全优化 / 轨迹修正)"]
        SAFE["GaeaRT Safety Manager (最终安全门禁 & MRM)"]
        MINCO --> OTMPC --> SAFE
    end
```

### 职责铁律
- **Layer 1（Prediction）**：绝不直接输出自车控制指令；负责 NN 主预测接入、Bayesian IMM 行为模式信念更新 $b_t(m)=P(m_t=m\mid z_{0:t})$、预测不确定性估计、概率校准与 OOD / 分歧检测。
- **Layer 2（Safety Representation）**：将多模态预测转化为规划器可消费的几何/动力学安全约束，保留多模态空间拓扑，叠加 49 t 单铰接半挂卡车双刚体动态扫掠包络 $\mathcal{E}_{\text{truck}}(t) = \mathcal{E}_{\text{tractor}}(t) \cup \mathcal{E}_{\text{trailer}}(t)$。
- **Layer 3（Planning Integration）**：`Dynamic MINCO` 负责平滑轨迹生成（不承担卡车动态安全证明）；`OT-MPC` 负责安全优化与轨迹修正（不替代最终安全仲裁）；`GaeaRT Safety Manager` 保留最终安全门禁与 MRM 仲裁权。

---

## 3. 五大基础设施与核心数据契约（先冻结契约再编码）

| 基础设施 | 定位 | 核心作用 |
|---|---|---|
| **Prediction Contract** | 独立接口契约 | 统一 NN、Bayesian IMM 与规划器的时间戳、坐标系、状态维度与有效性语义 |
| **Occupancy Contract** | 独立接口契约 | 统一概率占用/鲁棒占用多边形、膨胀来源与置信语义，解耦预测与规划器 |
| **Truck Geometry Library** | 独立几何/动力学模块 | 集中管理牵引车/挂车尺寸、轴距、鞍座偏移、铰接角与扫掠包络，禁止散落在 MPC 中 |
| **Scenario Regression** | 自动化回归套件 | 覆盖高速切入、前车急刹、路口转弯、连续弯道、低附着与分歧故障注入 |
| **Runtime Monitor** | 独立运行时监控 | 监控计算超时、预测时间戳过期、概率异常与确定性降级路径 |

### 核心数据结构骨架

```text
AgentPrediction
├── agent_id / agent_class
├── timestamp / frame_id
├── coordinate_frame / units / validity_horizon
├── prediction_source (neural | bayesian_imm | reachable_fallback)
├── modes[]
│   ├── mode_id
│   ├── probability
│   ├── trajectory[]
│   ├── covariance[] (显式标注维度语义，不默认补全航向/速度协方差)
│   └── validity
└── prediction_status (ok | degraded_fallback | disagreement_detected | invalid)
```

```text
SafetyOccupancy
├── agent_id
├── timestamp / time_grid
├── coordinate_frame
├── mode_id / mode_probability
├── occupancy_polygon (或 mode-conditioned occupancy tube)
├── uncertainty_margin (可追溯来源：预测/定位/模型误差)
├── confidence_semantics (probabilistic_calibrated | robust_bound | reachable_union)
└── validity
```

---

## 4. 五阶段研发路线（9–12 个月建议节奏，以阶段验收门禁为准）

| 阶段 | 对应 Gate | 建议周期 | 核心目标与交付物 |
|---|---|---|---|
| **Phase 0：原始复现与科学审查** | G0–G2 | 第 1–2 月 | **G0 已 PASS**（CASE 1–4 复现基线完成）；推进 G1 只读数学审查（重点核查 IMM 概率统计意义与校准、GMM 矩形压缩拓扑损失、优先级顺序耦合 vs 博弈）与 G2 受控修复 |
| **Phase 1：Bayesian Interaction Prediction Core** | G3–G4 | 第 2–4 月 | 最高优先级研发方向。建立不依赖原优化器的独立多智能体预测库：扩展行为模式集合（Lane Keeping / Lane Change / Acceleration / Deceleration / Yielding / Unknown-OOD）、NN + Bayesian IMM 双通路（**严禁轨迹直接加权平均**；分歧时取风险占用并集并触发保守约束）、概率校准与分歧监测 |
| **Phase 2：Multi-modal Occupancy & 交互约束** | G5 | 第 5–6 月 | 从单矩形升级为按模式保留拓扑的时序占用管（Mode-conditioned Occupancy Tube）；区分概率占用与鲁棒占用；交互建模按 L1（Bayesian 模式转移）→ L2（自车规划条件下的他车响应预测 $P(X_{\text{other}}\mid X_{\text{history}}, X_{\text{ego plan}})$）扎实推进，不提前引入复杂博弈均衡（L3） |
| **Phase 3：49 t 半挂卡车动态安全包络** | G6 | 第 7–8 月 | 目标配置：49 t、牵引车 ~7.5 m + 挂车 ~13 m 单铰接、60–80 km/h（须接入真实轴距、鞍座、牵引销与轴组参数）。分两层实现：Kinematic Articulated Model（内轮差、外摆、扫掠包络）→ Dynamic Articulated Model（轮胎侧向力、横摆动力学、制动与附着约束）；Python 科学基线验证后采用 C++17 工程化并做固定输入向量数值一致性回归 |
| **Phase 4：规划体系集成与系统验收** | G7–G8 | 第 9–12 月 | 对接 Dynamic MINCO、OT-MPC 与 GaeaRT Safety Manager；在 HR 实车数据回放、nuPlan 与自建卡车专项场景中验证安全性、有效性与实时性（目标 10 Hz，端到端 P95 ≤ 100 ms，并监控 P99 / worst-case） |

---

## 5. 长期研究方向、评测矩阵与核心消融

### 三条研究主线
- **方向 A（近期工程优先）：Bayesian Safety Fallback** — NN 主预测与 Bayesian 模型独立融合、概率校准与 OOD 保守降级；
- **方向 B（中期算法升级）：Counterfactual Interactive Prediction** — 基于自车候选动作的条件响应预测；
- **方向 C（核心工程差异化）：Articulated Truck Safety Planning** — 单铰接卡车动态扫掠包络与多模态不确定性联合建模。

### 全栈评价矩阵（不唯 ADE/FDE）
- **Prediction**：minADE、minFDE、NLL；
- **Calibration**：Brier Score、ECE、分时域真实轨迹覆盖率；
- **Occupancy**：GT Coverage、**False-safe Rate**（高风险场景核心指标）、False-alarm Rate；
- **Interaction**：NN/IMM 分歧检出率、条件交互响应合理性；
- **Truck Safety & Dynamic Feasibility**：内轮差、外摆、路沿侵入、最小间距、铰接角/横摆角速度/横向加速度/制动边界；
- **Planning & Runtime**：碰撞率、约束违反率、任务完成率、P95 / P99 / Worst-case 耗时。

### 四组必做消融（验证 Bayesian 模块的真实安全增量）
1. `NN Only`
2. `Bayesian IMM Only`
3. `NN + IMM Fallback`
4. `NN + IMM + Conservative Reachability`

---

## 6. 明确不做的边界（Non-Goals）

| 明确不做 | 原因 |
|---|---|
| 直接把原 ISA-MPC 改车长当作半挂卡车 MPC | 乘用车运动学与 49 t 单铰接双刚体动力学失配 |
| 用 Bayesian IMM 替代神经网络主预测 | 放弃 NN 强预测能力得不偿失，二者应为互补双通路 |
| 直接对 NN 与 IMM 预测轨迹加权平均 | 会破坏多模态语义，生成两者都未预测的无效中间轨迹 |
| 过早引入完整多智能体博弈均衡求解 | 复杂度与实车验证成本过高，先夯实 L1/L2 |
| 未校准前把 IMM/GMM 数值当作真实碰撞概率 | 违反概率语义，必须严格区分校准概率与鲁棒安全边界 |
| 首轮直接全量重写 C++ | 先在 Python 跑通科学基线，再以固定向量对拍落地 C++17 |
| 用 HighD 离线结果声称半挂卡车实车安全 | 数据分布与车辆构型不匹配，必须依赖 HR 与卡车专项场景 |

---

## 7. 三阶段交付版本

- **`v0.1 — Bayesian Prediction Core`**（下一阶段主交付）：原始复现基线 + G1 数学审查 + 独立 IMM 模块 + NN Adapter + 模式概率/不确定性估计 + 离线评测库（不依赖原始 ISA-MPC 优化器）。
- **`v0.2 — Interaction Safety Layer`**：多模态时序占用管 + 多 Agent 交互约束 + NN/IMM 分歧处理 + 49 t 半挂卡车动态扫掠包络 + 标准 `SafetyOccupancy` 输出接口。
- **`v1.0 — Truck-aware Planning Integration`**：Dynamic MINCO / OT-MPC / GaeaRT Safety Manager 全链路集成、闭环场景回归、10 Hz 实时性与确定性 MRM 降级验收。
