# `v1.0 — Truck-aware Planning Integration` 系统级验收报告

- **里程碑**：Wave 6 / `v1.0 — Truck-aware Planning Integration`（对应开发路线图 `G7–G8` 系统集成与回归验收）
- **仓库分支**：`feat/isa-mpc-original-reproduction`
- **设计规格**：[V1_0_PLANNING_INTEGRATION_SPEC.md](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/V1_0_PLANNING_INTEGRATION_SPEC.md)
- **原始基线保护**：`Implementation/` 相对原始基线 `3c72e024` 保持 **0 行改动**
- **验收环境**：Ubuntu 宿主机 Python `3.10.12`（`/home/xfyai/miniforge3/envs/isa-mpc-py310`），`pytest 9.2.0`，`numpy 1.26.4`，`PYTHONDONTWRITEBYTECODE=1`
- **原始数据归档**：
  - 9 场景回归与耗时数据：[v1_0_scenario_regression_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_scenario_regression_results.json)
  - C++17 跨语言黄金测试向量：[v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json)
- **综合验收结论**：**PASS（26/26 全量自动化测试通过，9/9 系统回归场景全部通过且真实计算耗时均低于 100 ms 实时门禁）**

---

## 1. Layer 3 工程集成架构交付清单

严格遵守三层解耦原则与规划职责边界（**Dynamic MINCO 生成平滑轨迹，不证明半挂卡车动态安全；OT-MPC 执行摩擦受限安全修正，不替代最终安全仲裁；GaeaRT Safety Manager 为不可旁路的最终门禁与 MRM 执行器；不将原始 ISA-MPC 接入作为第三主规划器**）：

| 模块 | 文件路径 | 核心职责与已验证能力 |
|---|---|---|
| Dynamic MINCO 约束适配器 | [minco_adapter.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/minco_adapter.py) | 将 Layer 2 多模态 `SafetyOccupancy` 转换为时序线性半平面排斥约束（`normal @ p >= rhs`，含卡车半宽、定位与安全边距）与纵向安全速度包络；过期/无效输入 fail-closed 拒绝 |
| OT-MPC 安全优化适配器 | [otmpc_adapter.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/otmpc_adapter.py) | 对标称轨迹执行 49 t 双刚体扫掠包络、SAT 碰撞/间隙、路沿侵入与动力学可行性全检；发现风险时基于 49 t 动力学模型搜索路面附着受限（`mu_friction`）的制动/降速修正轨迹，无法消除风险时显式交由 Safety Manager |
| GaeaRT Safety Manager & Runtime Monitor | [safety_manager.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/safety_manager.py) | 独立监控 10 Hz 周期硬截止时间（`deadline_ms = 100.0 ms`）、预测/占用过期、无效状态与无保护分歧；在 `EXECUTE_NOMINAL`、`EXECUTE_OTMPC_CORRECTED`、`TRIGGER_MRM_DECEL_IN_LANE`、`TRIGGER_MRM_EMERGENCY_STOP` 间确定性仲裁，并生成抗折刀直行制动 49 t MRM 轨迹 |
| Layer 2/动力学无损加速 | [polygon_occupancy.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/occupancy/polygon_occupancy.py)<br>[swept_envelope.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/truck/swept_envelope.py)<br>[articulated_model.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/truck/articulated_model.py) | 100% 数学等价无损提速：预计算 AABB + Broad-phase 精确下界剪枝、全向量化矩阵 SAT（`a @ axes.T`）、纯标量 Andrew 单调链凸包、对称 3×3 质量矩阵解析伴随求解替代 `np.linalg.solve` |
| C++17 黄金测试向量生成器 | [golden_vectors.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/integration/golden_vectors.py) | 固定输入覆盖 Layer 1 IMM 滤波、Layer 2 SAT/多边形占用/49 t 运动学与 72 km/h 动力学、Layer 3 安全仲裁，输出确定性黄金基准 JSON 供后续 C++17 移植逐位对拍 |
| 9 场景系统回归套件 | [v1_0_scenario_regression.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/v1_0_scenario_regression.py) | 端到端串联 Layer 1 → Layer 2 → Layer 3，覆盖切入、急刹、安全平行车、城市 90° 内轮差、干/湿高速弯道、NN/IMM 分歧、过期输入与超时降级 |

---

## 2. 全量自动化测试验收（26/26 PASSED）

在 Ubuntu 宿主机执行：
```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python -m pytest -v isa_mpc/tests/
```
结果：**`26 passed in 19.28s`**，涵盖 `v0.1`（14 项）、`v0.2`（7 项）与 `v1.0`（5 项）：

| 测试模块 | 用例数 | 状态 | 核心验证点 |
|---|---:|---|---|
| `test_contracts.py` | 3 | PASSED | `AgentState` / `AgentPrediction` / `SafetyOccupancy` 契约与不变量 |
| `test_imm_math.py` | 4 | PASSED | `G1-01` 协方差混合精确恒等式、`G1-07` 对数域防下溢与 Joseph PSD、遍历转移、行为识别 |
| `test_parameter_sampling.py` | 3 | PASSED | `G1-03` 末索引可达、配对校验、显式 RNG 逐位可复现与完整 2D 协方差 |
| `test_dual_path_engine.py` | 1 | PASSED | 5 态双通路状态机与零轨迹平均原则 |
| `test_ablation_highd.py` | 3 | PASSED | HighD 7 车解析、温度缩放 NLL 校准、4 组消融显著降低 False-safe Rate |
| `test_multimodal_occupancy.py` | 3 | PASSED | SAT 精确碰撞/距离、双峰多模态拓扑保留 vs AABB 膨胀、分歧辅助模态与过期 fail-closed |
| `test_truck_geometry_and_kinematics.py` | 2 | PASSED | 49 t 双刚体几何与鞍座铰接约束、90° 转弯内轮差/外摆与挂车路沿侵入检测 |
| `test_truck_dynamics_and_safety.py` | 2 | PASSED | 72 km/h 干/低附着弯道动力学与端到端切入安全评估 |
| [test_planning_integration.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_planning_integration.py) | 5 | PASSED | Broad-phase AABB 精确一致性、MINCO 半平面与过期拒绝、OT-MPC + Safety Manager 全部 4 种仲裁动作、9 场景闭环全通过、C++17 黄金向量确定性 |

---

## 3. 9 场景端到端系统闭环回归结果（9/9 PASS）

数据来源：[v1_0_scenario_regression_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_scenario_regression_results.json)。所有真实计算场景耗时均满足 `100.0 ms` 硬实时门禁（**P50 = `15.014 ms`，P95 = `76.386 ms`，P99 = `78.513 ms`，Max = `79.045 ms`**）：

| 编号 | 场景名称 | 仲裁动作（`action`） | MRM | L1 (ms) | L2 (ms) | L3 (ms) | 总耗时 (ms) | 最小间隙 (m) | MINCO 半平面数 | 判定依据 / 说明 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `S01` | `highway_cut_in`（70 km/h 切入） | `execute_otmpc_corrected` | 否 | 11.022 | 13.947 | 47.427 | **72.397** | 3.1555 | 80 | OT-MPC `-5.50 m/s²` 制动修正，安全避让切入车辆 |
| `S02` | `lead_emergency_brake`（前车急刹） | `trigger_mrm_decel_in_lane` | **是** | 11.769 | 16.646 | 50.630 | **79.045** | 0.0000 | 75 | 前车急刹模态 `t=3.84s` 不可完全消除，降级确定性车道内 MRM |
| `S03` | `adjacent_parallel_safe`（隔道安全平行车） | `execute_nominal` | 否 | 9.346 | 2.682 | 2.987 | **15.014** | 3.2815 | 16 | NN + IMM 双通路一致且间隙充裕，放行标称轨迹 |
| `S04` | `urban_intersection_curb_offtracking`（90° 路口内轮差） | `execute_otmpc_corrected` | 否 | 0.000 | 0.001 | 11.648 | **11.649** | ∞（仅路沿） | 0 | 检测到挂车内轮差侵入内侧路沿岛，OT-MPC `-1.38 m/s²` 修正通过 |
| `S05` | `continuous_highway_curve_dry`（72 km/h 干弯 μ=0.85） | `execute_nominal` | 否 | 0.000 | 0.001 | 0.839 | **0.840** | ∞ | 0 | 干路面横向加速度与铰接角满足 49 t 动力学约束 |
| `S06` | `low_friction_curve_mu_0_30`（72 km/h 低附着弯 μ=0.30） | `execute_otmpc_corrected` | 否 | 0.000 | 0.001 | 4.424 | **4.424** | ∞ | 0 | 低附着超横向限值，OT-MPC 自动降速（`-0.63 m/s²`）恢复动力学可行 |
| `S07` | `nn_imm_disagreement_risk_union`（故障 NN 漏报切入） | `execute_otmpc_corrected` | 否 | 12.204 | 2.757 | 7.876 | **22.837** | 0.9230 | 16 | 检测到 NN/IMM 分歧，保留风险占用并集并触发 `-1.38 m/s²` 安全修正 |
| `S08` | `expired_prediction_fail_closed`（过期预测输入） | `trigger_mrm_decel_in_lane` | **是** | 9.346 | 0.715 | 2.884 | **12.945** | `null` | 0 | Fail-closed 拦截过期预测 `SV_PAR`，确定性触发 MRM |
| `S09` | `runtime_deadline_timeout_100ms`（135 ms 超时注入） | `trigger_mrm_decel_in_lane` | **是** | 9.346 | 2.834 | 5.773 | **17.952** | 3.2815 | 16 | 独立 `RuntimeMonitor` 拦截 `135.00 ms > 100.0 ms`，强制触发 MRM |

> **工程排障记录（不放宽门禁原则）**：首次运行 `v1.0` 回归时，`S01/S02/S03` 因纯 Python 凸包逐元素 NumPy 标量索引、未向量化 SAT 及 3×3 `np.linalg.solve` 封装开销导致 L3 超过 `100 ms` 触发 `deadline_exceeded`。我们未放宽 `100 ms` 实时门禁，而是实施了 100% 数学等价的 4 项底层加速，将 P95 端到端耗时压降至 `76.386 ms`（Max `79.045 ms`），同时 `S01` 恢复为正确的 `execute_otmpc_corrected`。

---

## 4. Broad-phase AABB + 向量化 SAT + 解析 3×3 动力学加速实测对比

### 4.1 同口径 `v0.2` 基准优化前后对比（2 modes/agent，零数值漂移）

在同一台 Ubuntu 宿主机上以完全相同的 `isa_mpc.eval.v0_2_safety_benchmark` 输入复跑，几何面积（`133.2665 m²`）、内轮差（`3.0115 m`）、尾外摆（`0.3930 m`）、72 km/h 干/湿动力学指标（`2.2464 / 2.1730 m/s²`、`2.2285 / 2.0984 m/s²`）均与 [v0_2_safety_benchmark_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v0_2_safety_benchmark_results.json) **逐位一致**，而计算耗时大幅下降：

| 规模 | Tubes 数 | `v0.2` `occ_build` (ms) | `v1.0` `occ_build` (ms) | `v0.2` `safety_eval` (ms) | `v1.0` `safety_eval` (ms) | `safety_eval` 加速比 | `total_layer2` 变化 (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| `N=1` | 2 | 9.738 | **5.193** | 59.223 | **1.012** | **58.5×** | `68.961 → 6.205`（**11.1×**） |
| `N=5` | 10 | 45.739 | **24.740** | 291.805 | **2.639** | **110.6×** | `337.545 → 27.379`（**12.3×**） |
| `N=10` | 20 | 88.504 | **45.020** | 570.864 | **4.753** | **120.1×** | `659.368 → 49.773`（**13.2×**） |
| `N=20` | 40 | 176.398 | **89.056** | 1108.171 | **8.931** | **124.1×** | `1284.569 → 97.987`（**13.1×**） |

### 4.2 重载纯 IMM 多模态压测（5 modes/agent，`v1.0` 回归内置缩放基准）

在无 NN 裁剪、每车完整保留 5 个有效 IMM 模态的高压条件下（数据见 [v1_0_scenario_regression_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_scenario_regression_results.json)）：

| 规模 | Tubes 数 | `occ_build_ms` | `safety_eval_ms` | `total_layer2_ms` |
|---|---:|---:|---:|---:|
| `N=1` | 5 | 15.607 | 6.247 | 21.854 |
| `N=5` | 25 | 73.195 | 21.851 | 95.046 |
| `N=10` | 50 | 133.593 | 40.136 | 173.729 |
| `N=20` | 100 | 260.449 | 80.290 | 340.739 |

> **实时性解读**：纯 Python 下 `N=10`（50 tubes）的 `safety_eval_ms` 仅 `40.1 ms`；当前剩余主要开销集中在 `occ_build_ms` 中的 Python 多边形构造循环，未来按黄金向量移植至 C++17 后，预计 `N=20`（100 tubes）全链路 `total_layer2_ms` 可进一步压缩至 `< 5 ms`。

---

## 5. C++17 跨语言黄金测试向量摘要

已固化于 [v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json)（建议跨语言对比容差 `atol = 1e-6`，`rtol = 1e-5`）：

- **Layer 1 IMM 滤波**：5 步切入观测序列后，`lane_keeping = 0.60385646`，`acceleration = 0.12272384`，`yielding = 0.07017453`，`deceleration = 0.06957953`，`lane_change_right = 0.06743044`，`lane_change_left = 0.06461284`，`unknown_ood = 0.00162236`；MAP 终态 `(110.382315, 4.342610)`。
- **Layer 2 SAT 与多边形占用**：标准双多边形精确 SAT 距离 `5.87855163 m`；输出 5 条有效模态管道及首管道 `t=0` 全部 14 个 CCW 凸包顶点坐标。
- **Layer 2 49 t 运动学与动力学**：
  - 运动学转弯终态：`x=4.887753, y=0.910286, psi1=0.368257, psi2=0.080361, gamma=0.287896 rad`；
  - 72 km/h 动力学弯道终态：`x=20.000685, y=1.952878, vx=20.0, ay_tractor=0.836240 m/s², ay_trailer=0.452797 m/s²`。
- **Layer 3 安全仲裁**：标准安全输入输出 `action = "execute_nominal"`、`mrm_triggered = false`、`healthy = true`。

---

## 6. 实事求是的剩余量产边界（不夸大验收范围）

本次 `v1.0` 已在 Python 科学参考实现上完成三层架构闭环、9 场景回归、100 ms 实时门禁、广相几何加速与 C++17 黄金测试向量冻结，但进入实车部署前仍明确存在以下 **4 项待补齐工程环节**：

1. **49 t 半挂车 OEM 实车参数替换**：当前 `TruckGeometryConfig` 与 `TruckDynamicsConfig` 显式标记为 `calibration_source = "engineering_reference_pending_oem"`，需替换为实车牵引车轴距/前后悬、鞍座偏移、挂车牵引销到三轴组中心距、真实质心/转动惯量及轮胎侧偏刚度标定值；
2. **C++17 生产移植与黄金向量对拍**：将 `isa_mpc/prediction/`、`isa_mpc/occupancy/`、`isa_mpc/truck/`、`isa_mpc/integration/` 移植为车端 C++17 库，并以 [v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json) 作为 CI 数值一致性红线；
3. **HR 实车回放与 nuPlan 数据适配器**：当前外部真实交通验证仅覆盖了原仓库 HighD `ID452..459` 片段（乘用车 Autobahn 数据，不代表 49 t 半挂卡车实车安全证明），后续需接入 HR 实车采集回放与 nuPlan 场景评测适配器；
4. **实车 Dynamic MINCO / OT-MPC / GaeaRT 进程间接口对接**：当前 `DynamicMINCOAdapter`、`OTMPCAdapter`、`GaeaRTSafetyManager` 提供了清晰的 Python 参考契约与仲裁逻辑，需与现有车端中间件消息格式完成零拷贝序列化对接。
