# `v0.2 — Interaction Safety Layer` 技术设计规格（L4 乘用车）

- **状态**：已冻结并验收通过（乘用车单刚体基线）
- **核心边界**：独立于具体规划求解器，将 Layer 1 的 `AgentPrediction` 转化为规划器可直接消费的多模态时序占用管道与乘用车动态扫掠安全报告。

---

## 1. 模块划分与契约

1. **多模态时序占用（[isa_mpc/occupancy/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/occupancy/multimodal_occupancy.py)）**：
   - 保留每个有效行为模式独立的时序凸多边形管道（$\mathcal{O}_i(t) = \bigcup_m \mathcal{O}_{i,m}(t)$），绝不把分离模态坍缩为单个 AABB；
   - 协方差椭圆外切八边形（含 $1/\cos(\pi/8)$ 过近似系数）与定向车身框做精确闵可夫斯基和，再对相邻时间步取连续扫掠凸包；
   - 分歧态（`DISAGREEMENT_DETECTED`）同时输出主模态与辅助 IMM 模态管道（风险并集，不做轨迹平均）；
   - 过期或 `INVALID` 预测一律 fail-closed 抛错拦截。

2. **单刚体 L4 乘用车模型与动态扫掠包络（[isa_mpc/ego/](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/ego/geometry.py)）**：
   - **默认参考配置（`passenger_car_reference_config`，全字段可配置注入）**：
     - 车长 `4.80 m`（前悬 `0.95 m` + 轴距 `2.85 m` + 后悬 `1.00 m`）、车宽 `1.90 m`；
     - 定位边距 `0.15 m` + 控制跟踪边距 `0.10 m`；
     - 整备质量 `1850 kg`、横摆转动惯量 `3200 kg·m²`、质心距前/后轴 `1.35 m / 1.50 m`；
     - 前/后轴侧偏刚度 `95,000 / 105,000 N/rad`、最高车速 `33.33 m/s`（`120 km/h`）、最大常用减速度 `8.0 m/s²`、制动响应延迟 `0.15 s`。
   - **两层运动模型（[vehicle_model.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/ego/vehicle_model.py)）**：
     - Tier 1 `KinematicBicycleModel`：RK4 精确前轮转向单车运动学，用于城市转弯扫掠路径与路沿侵入检查；
     - Tier 2 `DynamicBicycleModel`：含平滑摩擦饱和轮胎力 $F_y = -\mu F_z \tanh(C_\alpha \alpha / (\mu F_z))$ 的 2-DOF 横向/横摆动力学（8 子步 RK2），覆盖 `0–120 km/h` 横向加速度限值（$0.65 \mu g$）、横摆角速度、质心侧偏角与附着受限制动距离检查。
   - **动态扫掠包络与安全评估（[swept_envelope.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/ego/swept_envelope.py)）**：
     - 生成单刚体瞬时多边形与 `[t, t+1]` 连续扫掠凸包；
     - 预计算 AABB 广相剪枝 + 矩阵向量化精确 SAT 碰撞与最小欧氏距离检查；
     - 输出 `InteractionSafetyReport`（`is_safe`、`any_collision`、`min_clearance_m`、`earliest_conflict_time_s`、`recommended_max_speed_mps`、`curb_report`、`dynamic_report`、`conflicts`、`failure_reasons`）。

---

## 2. 验收门禁
- `test_multimodal_occupancy.py`、`test_ego_geometry_and_kinematics.py`、`test_ego_dynamics_and_safety.py` 全部通过；
- 干路面（`μ=0.85`）与低附着（`μ=0.30`）100 km/h 弯道动力学可行性准确区分；
- 高速 100 km/h 切入场景端到端检出碰撞并输出降速建议；
- `N=1, 5, 10, 20` 扩展性基准完成实测归档。
