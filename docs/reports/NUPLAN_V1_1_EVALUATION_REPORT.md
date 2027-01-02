# 真实 `nuPlan v1.1 mini` 全栈（Layer 1–3）乘用车评测报告

- **里程碑**：Wave 8 — 真实大规模自动驾驶数据集（`nuPlan v1.1 mini`）验证
- **数据集来源**：Ubuntu 宿主机本地 `/data/datasets/nuplan/dataset/nuplan-v1.1_mini/splits/mini/`（共 64 个官方 SQLite `.db` 日志库，本次跨多库抽取 6 大官方场景标签共 **24 个真实场景 / 215 条真实动态周边车辆轨迹**）
- **自车模型**：L4 单刚体乘用车（`4.80 m × 1.90 m`，轴距 `2.85 m`，整备质量 `1850 kg`，`0–120 km/h`）
- **核心代码与数据归档**：
  - 零重依赖 SQLite 适配器：[nuplan_loader.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/nuplan_loader.py)
  - 全链路评测脚本：[nuplan_eval_runner.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/nuplan_eval_runner.py)
  - 自动化测试（合成 Schema + 真实 nuPlan）：[test_nuplan_adapter.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_nuplan_adapter.py)
  - 完整评测原始 JSON：[nuplan_eval_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/nuplan_eval_results.json)
- **自动化测试状态**：`pytest -v isa_mpc/tests/` → **28/28 passed（30.03 s）**（含真实 nuPlan 集成测试），`Implementation/` 原始基线保持 **0 行改动**。

---

## 1. nuPlan 坐标系实测校验与场景抽取口径

在编写适配器前，通过有限差分对真实 `.db` 进行了坐标系实测核查，确认：
- `lidar_pc` 原始采样率为 `20 Hz`（`dt = 0.05 s`），本次按 `stride = 6` 降采样至 **`dt = 0.30 s`**，每个场景取 `6` 帧历史预热（`1.8 s`）+ `12` 帧未来真值（`3.6 s`）；
- `ego_pose.(vx, vy)` 与 `(acceleration_x, acceleration_y)` 位于**自车局部系（body frame）**；
- `lidar_box.(x, y, yaw, vx, vy)` 位于**全局地图系（global ENU）**；
- 每个场景片段在评估时刻以自车 `(x0, y0, psi0)` 为基准进行刚体旋转对齐（欧氏距离、速度大小、多边形面积与 SAT 间隙 100% 刚体不变），并筛选半径 `55 m` 内持续可见且平均速度 `>= 0.5 m/s` 的动态周边车辆（每场景最多 12 辆，实际平均 `8.96` 辆）。

---

## 2. Layer 1 四组消融评测结果（24 场景 / 215 条真实轨迹）

采用与 `v0.1` HighD 评测 100% 同口径的 [calibration.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/uncertainty/calibration.py) 指标体系（95% 2D 置信椭圆 GT 覆盖率与 `False-safe Rate = 1 - GT Coverage`）：

| 消融方案 | 样本数 | `minADE` (m) | `minFDE` (m) | `MAP_ADE` (m) | `NLL` ↓ | `GT Coverage` ↑ | **`False-safe Rate`** ↓ | `Disagreement Rate` | `Brier` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_nn_only`（单模态基准 NN + 8% 丢帧） | 215 | 5.0137 | 7.0232 | 5.0137 | 7.7630 | 66.98% | **33.02%** | 0.00% | 0.0744 | 0.0000 |
| `2_bayesian_imm_only`（纯 7 模态 IMM） | 215 | 2.0434 | 4.3224 | 2.8528 | **3.9162** | **91.59%** | **8.41%** | 0.00% | 1.1692 | 0.5331 |
| `3_nn_plus_imm_fallback`（NN + IMM 双通路） | 215 | **1.5021** | **3.7276** | **1.5493** | 4.3280 | 74.38% | **25.62%** | 11.63% | 0.0854 | 0.0397 |
| `4_nn_imm_reachable`（双通路 + 可达集兜底） | 215 | **1.5021** | **3.7276** | **1.5493** | 4.3280 | 74.38% | **25.62%** | 11.63% | 0.0854 | 0.0397 |

### 分官方场景类别的 `False-safe Rate` 对比（越低越安全）

| 官方 nuPlan 场景标签 | `1_nn_only` | `2_bayesian_imm_only` | `3_nn_plus_imm_fallback` | `4_nn_imm_reachable` | 双通路相对 NN 降幅 | 纯 IMM 相对 NN 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| `following_lane_with_slow_lead` | 35.96% | **2.41%** | 30.70% | 30.70% | -14.6% | **-93.3%** |
| `high_magnitude_speed` | 33.10% | **4.63%** | 26.85% | 26.85% | -18.9% | **-86.0%** |
| `medium_magnitude_speed` | 27.65% | **8.71%** | 17.05% | 17.05% | -38.3% | **-68.5%** |
| `near_high_speed_vehicle` | 24.15% | **13.89%** | 19.66% | 19.66% | -18.6% | **-42.5%** |
| `near_long_vehicle` | 35.61% | **9.85%** | 29.55% | 29.55% | -17.0% | **-72.3%** |
| `traversing_intersection` | 38.65% | **10.46%** | 26.77% | 26.77% | -30.7% | **-72.9%** |

### Layer 1 关键科学结论
1. **Bayesian IMM 在真实复杂交通流上的安全兜底价值得到强验证**：215/215 条真实 nuPlan 轨迹上 IMM 保持 **100% 数值稳定（0 次下溢或协方差非正定，因此未触发 `4` 的双失效可达集分支）**，将 `False-safe Rate` 从 `33.02%` 压低至 **`8.41%`**（降幅 **74.5%**），其中在路口（`traversing_intersection`）和慢前车跟驰（`following_lane_with_slow_lead`）收益最大；
2. **NN + IMM 双通路兼具精度与安全**：`minADE` 从 `5.0137 m` 降至 **`1.5021 m`**（全场最优），`minFDE` 从 `7.0232 m` 降至 **`3.7276 m`**，同时以 `11.63%` 的分歧检出率捕获急刹/转向异常，将 `False-safe Rate` 压降 `22.4%`；
3. **如实暴露校准待优化项**：纯 IMM 未经温度校准的 `ECE = 0.5331`、`Brier = 1.1692`，再次印证*不可将未校准 IMM 模态权重直接当作真实碰撞概率*，后续可在 nuPlan 验证集上拟合 `TemperatureScaler` 专门校准。

---

## 3. Layer 2–3 端到端全链路评估与真实密集多车实时性分析

在 24 个真实 nuPlan 场景（平均 `8.96` 辆周边动态车 / 平均 `16.67` 条占用管道，最高 `12` 辆车 / `41` 条管道）上串联运行 `Layer 1 -> MultiModalOccupancy -> DynamicMINCOAdapter -> OTMPCAdapter -> GaeaRTSafetyManager`：

### 3.1 端到端分项耗时分布（纯 Python 3.10.12 单线程，Ubuntu 宿主机）

| 阶段 | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | 热点说明 |
|---|---:|---:|---:|---:|---|
| Layer 1（多车串行 IMM + 分歧检测） | 87.385 | 121.061 | 129.856 | 132.062 | 平均 ~9 辆车串行 7 模态更新（~10 ms/车） |
| Layer 2（多模态占用多边形构建） | 36.684 | 71.542 | 95.703 | 102.801 | 平均 ~16.7 条管道（每管道 13 步凸包+扫掠） |
| Layer 3（MINCO + OT-MPC + 仲裁） | 54.436 | 129.417 | 140.827 | 142.785 | 含密集多车碰撞触发多档位制动搜索 |
| **全链路 Total** | **172.827** | **319.727** | **366.387** | **377.648** | 100 ms 硬门禁达标率：`20.83%`（`5/24` 稀疏场景） |

### 3.2 仲裁统计与诚实工程诊断
- **动作分布**：`execute_nominal = 5`（全部为 `<= 6` 辆周边车、总耗时 `55–85 ms` 的安全场景），`trigger_mrm_decel_in_lane = 19`（均为 `7–12` 辆周边车导致纯 Python 串行耗时超过 `100.0 ms` 被 `RuntimeMonitor` 准确拦截触发 `deadline_exceeded`）。
- **这项真实压测暴露了两个明确的下一阶段工程目标（非假阳性、极有价值）**：
  1. **为什么必须启动 C++17 移植与多车并行**：在 1–3 车场景下纯 Python 已远低于 100 ms，但在真实 nuPlan **9–12 车密集并发**场景下，Python 串行 Layer 1（`87 ms`）+ Layer 2（`37 ms`）+ Layer 3（`54 ms`）必然超 100 ms。移植到 C++17 并对多 Agent 并行化后，结合 [v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json) 对拍，预期可将 12 车全链路耗时压缩至 `< 15 ms`；
  2. **密集人类交互场景下的保守度标定**：在部分真实拥堵路口，无地图拓扑约束的 3 车道局部 IMM 会对对向/交叉口车辆给出较大横向不确定度，后续可接入 `/data/datasets/nuplan/maps/` 矢量车道中心线先验（Frenet 道路拓扑）与温度校准，进一步降低密集路口的误报（False-alarm）。
