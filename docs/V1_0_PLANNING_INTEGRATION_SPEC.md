# `v1.0 — Planning Integration` 技术设计规格（L4 乘用车）

- **状态**：已冻结并验收通过（乘用车单刚体基线）
- **核心原则**：不引入原始 ISA-MPC 作为第三个主规划器，严格保持 `Dynamic MINCO`（平滑轨迹生成）→ `OT-MPC`（附着受限安全优化修正）→ `GaeaRT Safety Manager`（最终不可旁路门禁与确定性 MRM）的职责隔离。

---

## 1. Layer 3 组件接口

1. **`DynamicMINCOAdapter`**（[minco_adapter.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/minco_adapter.py)）：
   - 输入：参考轨迹 `Sequence[EgoPose]`、Layer 2 多模态 `Sequence[SafetyOccupancy]`、当前时钟 `now`、走廊边界及限速（默认乘用车高速上限 `33.33 m/s = 120 km/h`）；
   - 输出：`MINCOConstraintBundle`（时序线性半平面排斥约束 `normal @ [x, y] >= rhs` + 逐时刻安全速度上限 `max_speed_profile_mps`）；
   - 门禁：任何过期或 `validity=False` 的占用立即抛出 `ValueError`（fail-closed）。

2. **`OTMPCAdapter`**（[otmpc_adapter.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/otmpc_adapter.py)）：
   - 先用 `InteractionSafetyEvaluator` 验证标称轨迹；若安全直接返回 `was_corrected=False`；
   - 若存在碰撞、间隙不足、路沿侵入或动力学违规，则基于 `DynamicBicycleModel` 搜索摩擦受限制动修正方案（`decel_fractions = (0.20, 0.40, 0.60, 0.80, 1.0)`，低附着横向违规时同步适度缩减转角），复核全部安全约束；
   - 若全档位修正仍无法消除风险，返回 `correction_succeeded=False` 移交 Safety Manager。

3. **`RuntimeMonitor` & `GaeaRTSafetyManager`**（[safety_manager.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/safety_manager.py)）：
   - `RuntimeMonitor` 独立检查：`elapsed_ms > 100.0 ms`（10 Hz 周期硬截止时间）、过期预测/占用、`INVALID` 状态、以及无辅助 IMM 模态保护的分歧态；
   - `GaeaRTSafetyManager` 不可旁路仲裁为四类动作：
     - `EXECUTE_NOMINAL`
     - `EXECUTE_OTMPC_CORRECTED`
     - `TRIGGER_MRM_DECEL_IN_LANE`
     - `TRIGGER_MRM_EMERGENCY_STOP`（碰撞发生时间 `<= 1.2 s` 时）
   - 触发 MRM 时通过 `DynamicBicycleModel` 生成直行（`delta_cmd = 0.0`）、附着受限的确定性减速轨迹。

4. **C++17 跨语言黄金测试向量（[golden_vectors.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/golden_vectors.py)）**：
   - 冻结 Layer 1 IMM、Layer 2 SAT/占用/乘用车运动学与 100 km/h 动力学、Layer 3 安全仲裁的确定性参考输出（`schema_version = "v1.0-passenger-car"`），推荐数值对拍容差 `atol=1e-6, rtol=1e-5`。

---

## 2. 9 场景系统闭环回归矩阵

| 编号 | 场景 | 核心验证目标 |
|---|---|---|
| `S01` | 100 km/h 高速切入 | Layer 1→2→3 检出切入并触发 OT-MPC 制动或 MRM |
| `S02` | 100 km/h 前车急刹 | 前车 `-5.5 m/s²` 急刹触发 OT-MPC 或 MRM |
| `S03` | 隔道安全平行车 | 正常 NN+IMM 一致双通路放行 `EXECUTE_NOMINAL` |
| `S04` | 城市 90° 路口路沿岛 | 检出扫掠侵入并触发 OT-MPC/MRM 保护 |
| `S05` | 100 km/h 干弯道（μ=0.85） | 动力学可行放行 `EXECUTE_NOMINAL` |
| `S06` | 100 km/h 低附着弯道（μ=0.30） | 检出超横向限值并自动降速修正 |
| `S07` | NN/IMM 分歧漏报切入 | 故障 NN 漏报切入，风险并集触发保护 |
| `S08` | 过期/陈旧预测输入 | Fail-closed 拒绝并触发 `TRIGGER_MRM_DECEL_IN_LANE` |
| `S09` | 135 ms 超时注入 | 独立超时门禁触发 `TRIGGER_MRM_DECEL_IN_LANE` |
