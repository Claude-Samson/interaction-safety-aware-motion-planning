# L4 自动驾驶 Bayesian Interaction Prediction & Safety Constraint Framework 架构说明

- **目标车型定位**：L4 自动驾驶乘用车（单刚体参考基线：长 `4.80 m`、宽 `1.90 m`、轴距 `2.85 m`、整备质量 `1850 kg`，覆盖城市 `0–60 km/h` 与高速 `60–120 km/h`，全参数可配置注入）
- **核心架构判断**：不将本仓库发展为第三个主 MPC 规划器，而是保留原始 ISA-MPC 中真正高价值的思想——**Bayesian 多模态行为信念估计、多模态时序占用表示、以及面向自车几何与动力学的动态安全约束**——构建三层严格解耦的预测与安全框架，无缝对接 Dynamic MINCO、OT-MPC 与 GaeaRT Safety Manager。

---

## 一、三层严格解耦架构

```mermaid
flowchart LR
  subgraph L1["Layer 1 · Bayesian Interaction Prediction (v0.1)"]
    NN["NN 主预测适配器"]
    IMM["Bayesian IMM 多模态滤波"]
    DM["分歧与 OOD 监控"]
    RF["运动学可达集兜底"]
    NN --> DM
    IMM --> DM
    DM --> RF
  end

  subgraph L2["Layer 2 · Interaction Safety Layer (v0.2)"]
    MO["多模态时序占用管道<br/>(保留分离拓扑)"]
    EGO["单刚体乘用车几何<br/>运动学/动力学自行车模型"]
    ENV["动态扫掠包络 &<br/>Broad-phase AABB + SAT 安全评估"]
    MO --> ENV
    EGO --> ENV
  end

  subgraph L3["Layer 3 · Planning Integration (v1.0)"]
    MINCO["Dynamic MINCO 约束适配器<br/>(平滑轨迹生成)"]
    OT["OT-MPC 安全优化适配器<br/>(附着受限安全修正)"]
    SM["GaeaRT Safety Manager &<br/>Runtime Monitor (最终门禁 + MRM)"]
    MINCO --> OT --> SM
  end

  L1 -->|"AgentPrediction 契约"| L2
  L2 -->|"SafetyOccupancy + 安全报告"| L3
```

### 职责边界铁律
1. **Layer 1 只做行为预测与不确定性估计**，绝不直接输出自车控制量；NN 与 IMM 轨迹绝不做加权平均，分歧时保留双方独立模态形成风险并集；
2. **Layer 2 将预测转化为规划器可消费的安全约束**，独立保留多模态拓扑，输出精确 SAT 碰撞/间隙、路沿侵入与自车动力学可行性评估；
3. **Layer 3 严守规划职责分工**：Dynamic MINCO 负责平滑轨迹生成、不声明最终动态安全证明；OT-MPC 负责安全优化与制动修正、不替代最终安全仲裁；GaeaRT Safety Manager 是不可旁路的最终门禁，在安全违约、过期输入或超过 100 ms 实时截止时间时确定性触发 MRM。

---

## 二、仓库模块总览

| 层次 | 目录 / 文件 | 核心能力 |
|---|---|---|
| 原始基线（冻结） | `Implementation/` + `reproduction/` | 原始 ISA-MPC / SC-MPC CASE 1–4 基线（`3c72e024` 零改动）与复现归档 |
| 数据契约 | [isa_mpc/interfaces/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/interfaces/contracts.py) | `AgentState`、`AgentPrediction`、`ModePrediction`、`SafetyOccupancy` 强校验契约 |
| Layer 1 预测核心 | [isa_mpc/prediction/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/prediction/dual_path_engine.py) + [isa_mpc/uncertainty/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/uncertainty/calibration.py) | 7 模态 Bayesian IMM、NN 适配器、JS/L2/Mahalanobis 分歧检测、运动学可达集、温度校准 |
| Layer 2 多模态占用 | [isa_mpc/occupancy/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/occupancy/multimodal_occupancy.py) | 协方差椭圆闵可夫斯基膨胀、多模态时序占用管道、Broad-phase AABB + 向量化 SAT |
| Layer 2 乘用车模型 | [isa_mpc/ego/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/ego/vehicle_model.py) | 单刚体乘用车几何、RK4 运动学单车模型、2-DOF 非线性饱和动力学单车模型、连续扫掠包络 |
| Layer 3 规划集成 | [isa_mpc/integration/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/safety_manager.py) | Dynamic MINCO 约束适配器、OT-MPC 修正器、GaeaRT Safety Manager、Runtime Monitor、C++17 黄金向量 |
| 评测与回归 | [isa_mpc/eval/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/v1_0_scenario_regression.py) + [isa_mpc/tests/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_planning_integration.py) | HighD 4 组消融、Layer 2 乘用车安全基准、9 场景闭环回归、26 项全量自动化测试 |
