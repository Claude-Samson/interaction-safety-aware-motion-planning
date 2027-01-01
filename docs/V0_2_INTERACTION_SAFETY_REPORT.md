# `v0.2 — Interaction Safety Layer` 验收报告（L4 乘用车）

- **里程碑**：`v0.2 — Interaction Safety Layer`（Layer 2 多模态时序占用 + 单刚体 L4 乘用车模型与动态扫掠包络）
- **设计规格**：[V0_2_INTERACTION_SAFETY_LAYER_SPEC.md](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/V0_2_INTERACTION_SAFETY_LAYER_SPEC.md)
- **原始基准数据**：[v0_2_safety_benchmark_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v0_2_safety_benchmark_results.json)
- **验收环境**：Ubuntu 宿主机 Python `3.10.12`（`pytest 9.2.0`，`numpy 1.26.4`）
- **验收结论**：**PASS（Layer 2 全部 7 项测试及全量 26 项测试全部通过）**

---

## 1. 乘用车配置基线
- `calibration_source`: `passenger_car_reference_config`（全参数可按目标实车替换）
- 尺寸与质量：`4.80 m × 1.90 m`，轴距 `2.85 m`，整备质量 `1850 kg`，最高运行车速 `33.33 m/s`（`120 km/h`）。

---

## 2. 核心实测验收结果

### 2.1 城市 90° 转向扫掠包络与路沿侵入检测
| 指标 | 实测值 | 说明 |
|---|---:|---|
| 最大前轮转角 | `20.054°` | 城市路口标准左转 |
| 最小后轴转弯半径 | `7.808 m` | $L / \tan(\delta)$ 精确一致 |
| 前悬外摆（`max_front_overhang_swing_m`） | `0.8452 m` | 排除起止纵向投影后的真实扫掠外摆 |
| 后悬外摆（`max_rear_overhang_swing_m`） | `0.1102 m` | 后保险杠外扫量 |
| 内侧路沿障碍岛检测（`curb_intruded`） | `true`（深度 `0.05 m`） | 精准检出扫掠凸包与禁行多边形相交 |

### 2.2 高速 100 km/h（`27.78 m/s`）弯道动力学：干路面 vs 低附着路面
| 工况（`delta = 0.014 rad`） | 可行性 | 最大横向加速度 `max_ay` | 横向限值 `ay_limit` | 最小制动停车距离 | 违规项 |
|---|---|---:|---:|---:|---|
| 干路面（`μ = 0.85`） | **可行（`true`）** | `2.4965 m/s²` | `5.4182 m/s²` | `55.601 m` | 无 |
| 低附着湿滑（`μ = 0.30`） | **不可行（`false`）** | `2.3099 m/s²` | `1.9123 m/s²` | `149.897 m` | `ego_ay_exceeded:2.31>1.91m/s^2(mu=0.30)` |

### 2.3 端到端 Layer 1 → Layer 2 高速 100 km/h 切入安全评估
- 周围车辆切入经 Bayesian IMM 输出 `5` 条有效模态管道；
- `InteractionSafetyEvaluator` 检出碰撞（`is_safe = false`，`any_collision = true`，`earliest_conflict_time_s = 0.96 s`，`min_clearance_m = 0.0 m`），并向 Layer 3 输出保守推荐速度上限 `recommended_max_speed_mps = 3.038 m/s`。

### 2.4 多模态拓扑保留与多车实时扩展性（Broad-phase AABB + 向量化 SAT）
- 独立单测 [test_multimodal_occupancy.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_multimodal_occupancy.py) 验证分离双模态拓扑完整保留且无单 AABB 虚假占用合并；
- 多车扩展性实测（2 modes/agent，纯 Python 3.10.12）：

| 规模 | Tubes 数 | `occ_build_ms` | `safety_eval_ms` | `total_layer2_ms` |
|---|---:|---:|---:|---:|
| `N=1` | 2 | 5.141 | **1.821** | **6.961** |
| `N=5` | 10 | 26.183 | **8.724** | **34.906** |
| `N=10` | 20 | 49.365 | **16.096** | **65.461** |
| `N=20` | 40 | 96.111 | **31.807** | **127.918** |
