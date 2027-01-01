# `v1.0 — Planning Integration` 系统级验收报告（L4 乘用车）

- **里程碑**：Wave 7 / `v1.0 — Passenger-Car Planning Integration`（三层架构全面收敛为单刚体 L4 乘用车，彻底移除卡车专属代码）
- **目标车型**：L4 乘用车参考基线（`4.80 m × 1.90 m`，轴距 `2.85 m`，整备质量 `1850 kg`，`0–120 km/h`，全参数可配置注入）
- **设计规格**：[V1_0_PLANNING_INTEGRATION_SPEC.md](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/V1_0_PLANNING_INTEGRATION_SPEC.md)
- **原始基线保护**：`Implementation/` 相对原始基线 `3c72e024` 保持 **0 行改动**
- **验收环境**：Ubuntu 宿主机 Python `3.10.12`（`/home/xfyai/miniforge3/envs/isa-mpc-py310`），`pytest 9.2.0`，`numpy 1.26.4`，`PYTHONDONTWRITEBYTECODE=1`
- **原始数据归档**：
  - `v0.2` 乘用车基准：[v0_2_safety_benchmark_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v0_2_safety_benchmark_results.json)
  - `v1.0` 9 场景回归数据：[v1_0_scenario_regression_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_scenario_regression_results.json)
  - C++17 跨语言黄金测试向量：[v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json)
- **综合验收结论**：**PASS（26/26 全量自动化测试通过，9/9 乘用车系统回归场景全部在 100 ms 实时门禁内通过）**

---

## 1. 全量自动化测试验收（26/26 PASSED）

在 Ubuntu 宿主机执行：
```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python -m pytest -v isa_mpc/tests/
```
结果：**`26 passed in 22.66s`**，全部测试覆盖 Layer 1–3：

| 测试模块 | 用例数 | 状态 | 核心验证点 |
|---|---:|---|---|
| `test_contracts.py` | 3 | PASSED | `AgentState` / `AgentPrediction` / `SafetyOccupancy` 强契约校验 |
| `test_imm_math.py` | 4 | PASSED | `G1-01` 协方差混合恒等式、`G1-07` 对数域防下溢与 Joseph PSD、遍历转移、行为识别 |
| `test_parameter_sampling.py` | 3 | PASSED | `G1-03` 末索引可达、配对校验、显式 RNG 逐位可复现与完整 2D 协方差 |
| `test_dual_path_engine.py` | 1 | PASSED | 5 态双通路状态机与零轨迹平均原则 |
| `test_ablation_highd.py` | 3 | PASSED | HighD 7 车解析、温度缩放 NLL 校准、4 组消融降低 False-safe Rate |
| `test_multimodal_occupancy.py` | 3 | PASSED | SAT 精确碰撞/距离、多模态拓扑保留 vs AABB 膨胀、分歧辅助模态与过期 fail-closed |
| [test_ego_geometry_and_kinematics.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_ego_geometry_and_kinematics.py) | 2 | PASSED | 4.80 m 乘用车几何/边距、城市 90° 转向扫掠外摆与路沿障碍岛检测 |
| [test_ego_dynamics_and_safety.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_ego_dynamics_and_safety.py) | 2 | PASSED | 100 km/h 干/低附着弯道动力学可行性、端到端高速切入安全评估 |
| [test_planning_integration.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_planning_integration.py) | 5 | PASSED | Broad-phase AABB 精确一致性、MINCO 约束与过期拒绝、OT-MPC + Safety Manager 4 类仲裁、9 场景回归、C++17 黄金向量确定性 |

---

## 2. 9 场景乘用车闭环回归结果（9/9 PASS）

数据来源：[v1_0_scenario_regression_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_scenario_regression_results.json)。全部 9 个场景真实计算耗时远低于 `100.0 ms` 实时红线（**P50 = `15.088 ms`，P95 = `65.352 ms`，P99 = `67.128 ms`，Max = `67.572 ms`**）：

| 编号 | 场景名称 | 仲裁动作（`action`） | MRM | L1 (ms) | L2 (ms) | L3 (ms) | 总耗时 (ms) | 最小间隙 (m) | MINCO 半平面数 | 判定依据 / 说明 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `S01` | `highway_cut_in`（100 km/h 切入） | `execute_otmpc_corrected` | 否 | 11.641 | 14.610 | 35.769 | **62.021** | 4.5865 | 80 | OT-MPC `-7.50 m/s²` 制动修正，安全避让切入车辆 |
| `S02` | `lead_emergency_brake`（100 km/h 前车急刹） | `trigger_mrm_decel_in_lane` | **是** | 11.965 | 14.860 | 40.747 | **67.572** | 0.0000 | 77 | 极端减速模态碰撞不可消除，降级确定性车道内 MRM |
| `S03` | `adjacent_parallel_safe`（隔道安全平行车） | `execute_nominal` | 否 | 10.086 | 3.125 | 1.877 | **15.088** | 3.5546 | 16 | NN + IMM 双通路一致且间隙充裕，放行标称轨迹 |
| `S04` | `urban_intersection_curb_avoidance`（90° 路口路沿岛） | `execute_otmpc_corrected` | 否 | 0.000 | 0.001 | 9.689 | **9.689** | ∞（仅路沿） | 0 | 检出扫掠侵入路沿障碍岛，OT-MPC `-3.00 m/s²` 安全修正 |
| `S05` | `continuous_highway_curve_dry`（100 km/h 干弯 μ=0.85） | `execute_nominal` | 否 | 0.000 | 0.001 | 0.423 | **0.424** | ∞ | 0 | 干路面横向加速度与横摆率满足乘用车动力学约束 |
| `S06` | `low_friction_curve_mu_0_30`（100 km/h 低附着弯 μ=0.30） | `execute_otmpc_corrected` | 否 | 0.000 | 0.001 | 3.011 | **3.012** | ∞ | 0 | 低附着超横向限值，OT-MPC 降速（`-0.53 m/s²`）恢复可行 |
| `S07` | `nn_imm_disagreement_risk_union`（故障 NN 漏报切入） | `execute_otmpc_corrected` | 否 | 10.073 | 2.842 | 8.769 | **21.683** | 1.8180 | 16 | 检出 NN/IMM 分歧，保留风险并集并触发 `-3.00 m/s²` 修正 |
| `S08` | `expired_prediction_fail_closed`（过期预测输入） | `trigger_mrm_decel_in_lane` | **是** | 10.086 | 0.673 | 2.211 | **12.970** | `null` | 0 | Fail-closed 拒绝过期预测，确定性触发 MRM |
| `S09` | `runtime_deadline_timeout_100ms`（135 ms 超时注入） | `trigger_mrm_decel_in_lane` | **是** | 10.086 | 2.871 | 4.032 | **16.989** | 3.5546 | 16 | 独立 `RuntimeMonitor` 拦截超时并触发 MRM |

---

## 3. 重载纯 IMM 多车扩展性（5 modes/agent）

| 规模 | Tubes 数 | `occ_build_ms` | `safety_eval_ms` | `total_layer2_ms` |
|---|---:|---:|---:|---:|
| `N=1` | 5 | 14.806 | **4.572** | **19.377** |
| `N=5` | 25 | 74.858 | **20.452** | **95.310** |
| `N=10` | 50 | 143.579 | **40.483** | **184.062** |
| `N=20` | 100 | 276.731 | **76.041** | **352.771** |

---

## 4. C++17 跨语言黄金测试向量摘要

归档于 [v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json)（`schema_version = "v1.0-passenger-car"`，建议跨语言对比容差 `atol=1e-6, rtol=1e-5`）：

- **Layer 1 IMM**：5 步切入观测后 7 模态后验概率总和为 `1.0`（`lane_keeping=0.59910441`），MAP 终态 `(110.607536, 4.373129)`；
- **Layer 2 SAT 与多边形占用**：`4.8 m × 1.9 m` 与 `4.5 m × 1.9 m` 定向框精确 SAT 距离 `4.24898307 m`；首管道 `t=0` 全部 14 个凸包顶点；
- **Layer 2 乘用车运动学与 100 km/h 动力学**：
  - 运动学终态：`x=5.715174, y=1.574223, psi=0.537562`；
  - 100 km/h 动力学终态：`x=27.777100, y=2.237379, psi=0.054219, vx=27.78, ay=1.776174 m/s²`；
- **Layer 3 安全仲裁**：标准安全输入输出 `action = "execute_nominal"`、`mrm_triggered = false`、`healthy = true`。

---

## 5. 后续车端落地边界
1. **实车参数标定替换**：将 `EgoGeometryConfig` / `EgoDynamicsConfig` 替换为具体目标乘用车实车轴距、质心位置与轮胎侧偏刚度；
2. **C++17 生产移植与黄金向量 CI 对拍**：以 [v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json) 作为数值一致性红线；
3. **nuPlan / 实车回放评测**：在 HighD 之外接入 nuPlan 与实车闭环场景库进一步校准模式概率与分歧阈值；
4. **中间件接口对接**：将 `DynamicMINCOAdapter`、`OTMPCAdapter` 与 `GaeaRTSafetyManager` 对接至车端通信消息格式。
