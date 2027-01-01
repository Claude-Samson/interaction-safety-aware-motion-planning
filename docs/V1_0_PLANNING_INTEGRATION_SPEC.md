# `v1.0 — Truck-aware Planning Integration` 技术设计规格书

> 文档类型：Layer 3 规划集成与安全仲裁规格（Architect Design Freeze）  
> 日期：2027-01-01  
> 对应阶段：Phase 4 / G7–G8（`v1.0 — Truck-aware Planning Integration`）  
> 依赖前置：`v0.1` PASS（[V0_1_BAYESIAN_PREDICTION_EVAL_REPORT.md](V0_1_BAYESIAN_PREDICTION_EVAL_REPORT.md)）、`v0.2` PASS（[V0_2_INTERACTION_SAFETY_REPORT.md](V0_2_INTERACTION_SAFETY_REPORT.md)）  
> 编写角色：Tech Lead（接口契约、仲裁状态机、MRM 降级与 C++17 对拍向量冻结）

---

## 1. 系统链路与职责边界（绝不越权）

```mermaid
flowchart TD
    L1["Layer 1: DualPathPredictionEngine<br/>(NN + Bayesian IMM + Disagreement)"] -->|"AgentPrediction"| L2A["Layer 2-A: MultiModalOccupancyBuilder<br/>(Mode-conditioned Occupancy Tubes)"]
    L2A -->|"list[SafetyOccupancy]"| MINCO["DynamicMINCOAdapter<br/>导出时空半平面约束 + 安全车速上限"]
    L2A -->|"list[SafetyOccupancy]"| OTMPC["OTMPCAdapter<br/>49t 动力学安全轨迹修正与重校验"]
    MINCO -->|"MINCOConstraintBundle"| OTMPC
    OTMPC -->|"Nominal / Corrected Trajectory"| SM["GaeaRTSafetyManager + RuntimeMonitor<br/>最终安全门禁、超时/过期监控与 MRM 仲裁"]
    SM -->|"EXECUTE_NOMINAL / EXECUTE_OTMPC_CORRECTED"| EXEC["执行规划轨迹"]
    SM -->|"TRIGGER_MRM_DECEL_IN_LANE / TRIGGER_MRM_EMERGENCY_STOP"| MRM["确定性 MRM 降级轨迹"]
```

### 不可违背的工程铁律
1. **Dynamic MINCO** 只消费 Layer 2 导出的时空约束与参考安全车速，不承担半挂卡车动力学安全证明；
2. **OT-MPC** 只在标称轨迹不满足安全间隙或动力学约束时执行确定性安全修正（基于 49 t 动力学模型前向推演），**绝不替代最终安全仲裁**；
3. **GaeaRT Safety Manager** 掌握唯一最终放行权：任何输入过期、预测 `INVALID`、运行时超时（超过 10 Hz / 100 ms deadline）、概率非法或修正后仍存在碰撞/路沿侵入/动力学越界，**一律 fail-closed 触发确定性 MRM**，绝不透传过期占用或未验证轨迹；
4. 原始 `Implementation/` 保持零改动，原 Moving-Target MPC 不接入本集成链路。

---

## 2. Layer 3 核心接口与仲裁状态机

### 2.1 `DynamicMINCOAdapter`（`isa_mpc/integration/minco_adapter.py`）
- 输入：49 t 参考轨迹 `ref_poses`、周边 `SafetyOccupancy` 列表、时钟 `now`、道路边界；
- 校验：强制拦截任意过期或无效的 `SafetyOccupancy`；
- 输出：`MINCOConstraintBundle`
  - `halfplane_constraints`: 每步针对各冲突风险模式导出的线性排斥半平面 $n^\top p \ge b$（外法向从障碍质心指向自车参考点，含 49 t 车宽半宽与安全裕度）；
  - `max_speed_profile_mps`: 按步长计算的纵向安全速度上限数组；
  - `valid_until_timestamp`：取全部输入占用的最小截止时间（短板原则）。

### 2.2 `OTMPCAdapter`（`isa_mpc/integration/otmpc_adapter.py`）
- 输入：候选标称轨迹 `nominal_poses`、初始 `DynamicTruckState`、周边 `SafetyOccupancy`、路面附着 `mu_friction`、道路边界；
- 机制：
  1. 先经 `SweptEnvelopeBuilder` + `InteractionSafetyEvaluator` 检查标称轨迹；若已安全且满足动力学可行性，零改动透传；
  2. 若检测到碰撞风险、间隙不足或弯道横向加速度超限，沿摩擦受限纵向减速度网格（`a_cmd in [-0.25*a_max, ..., -a_max]`）通过 `DynamicArticulatedModel` 前向推演生成满足 49 t 动力学约束的候选修正轨迹，并选择**首个通过全套双刚体扫掠包络 + 路沿 + 动力学安全检查且减速最温和**的修正轨迹；
  3. 若全部修正档位均无法满足安全门禁，明确标记 `correction_succeeded = False`，交由 `GaeaRTSafetyManager` 仲裁 MRM。

### 2.3 `GaeaRTSafetyManager` 与 `RuntimeMonitor`（`isa_mpc/integration/safety_manager.py`）
- 最终仲裁枚举 `SafetyAction`：
  - `EXECUTE_NOMINAL`
  - `EXECUTE_OTMPC_CORRECTED`
  - `TRIGGER_MRM_DECEL_IN_LANE`（温和受控本车道减速停靠，遵循 49 t 气刹滞后与 $\mu$ 附着）
  - `TRIGGER_MRM_EMERGENCY_STOP`（紧急最大附着受限全制动）
- `RuntimeMonitor` 硬门禁：
  - 端到端计算耗时 `elapsed_ms > deadline_ms`（默认 `100.0 ms`）→ 强制 MRM；
  - 任意预测/占用过期（`now > valid_until_timestamp`）或 `PredictionStatus.INVALID` → 强制 MRM；
  - 存在未受控 `DISAGREEMENT_DETECTED` 且无独立 IMM 风险并集 → 强制保守降级。

---

## 3. 性能优化与 C++17 黄金对拍向量

1. **Layer 2 Broad-Phase AABB + Narrow-Phase SAT 加速**：
   - 在 `polygon_occupancy.py` 与 `swept_envelope.py` 引入数学严格下界 $d_{\text{AABB}}(A, B) \le d_{\text{exact}}(A, B)$：当 $d_{\text{AABB}} > \max(d_{\text{safe}}, d_{\min})$ 时直接跳过逐边 SAT 距离循环，并向量化点到线段距离计算，**保持碰撞与最小间距结果完全等价**同时大幅压缩多 Agent 耗时。
2. **C++17 数值一致性黄金向量（`golden_vectors.py`）**：
   - 固化固定随机种子（`seed=42`）下的输入与精确输出落盘至 `docs/v1_0_cpp17_golden_vectors.json`，覆盖 IMM 混合/更新、多模态占用多边形顶点、49 t 运动学/动力学单步推演、SAT 距离与 Safety Manager 仲裁结论，作为后续 C++17 工程落地时的 `atol=1e-6` 回归基准。

---

## 4. 九大系统场景回归与验收门禁（对应路线图 §12.1）

| 场景 ID | 场景名称 | 期望仲裁与验证重点 |
|---|---|---|
| `S01` | 高速 Cut-in（70 km/h） | 检出切入冲突，OT-MPC 安全减速或 MRM，0 碰撞 |
| `S02` | 前车急刹（70 km/h） | 满足 49 t 制动距离可行性，及时减速避撞 |
| `S03` | 相邻车道并行 | 侧向安全间距校验，安全并行放行或预警 |
| `S04` | 城市路口 90° 转弯 | 挂车内轮差路沿侵入被门禁拦截（触发 MRM），零漏检 |
| `S05` | 连续高速弯道（干路面 $\mu=0.85$） | 动力学可行且无冲突，放行 `EXECUTE_NOMINAL` |
| `S06` | 低附着弯道/制动（$\mu=0.30$） | 检出侧向附着超限，OT-MPC 降速修正或触发 MRM |
| `S07` | NN / IMM 显著分歧 | 检出分歧，保留 IMM 独立风险并集，避免漏撞 |
| `S08` | 过期 / 缺失预测输入 | Runtime Monitor 拦截过期占用，强制 `TRIGGER_MRM_*` |
| `S09` | 运行时超时（> 100 ms） | Runtime Monitor 拦截超时，强制确定性 MRM 降级 |
