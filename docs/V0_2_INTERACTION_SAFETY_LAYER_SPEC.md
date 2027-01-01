# `v0.2 — Interaction Safety Layer` 技术设计规格书

> 文档类型：Layer 2 核心算法与接口架构规格（Architect Design Freeze）  
> 日期：2027-01-01  
> 对应阶段：Phase 2 + Phase 3 / G5–G6（`v0.2 — Interaction Safety Layer`）  
> 依赖前置：`v0.1` PASS（[V0_1_BAYESIAN_PREDICTION_EVAL_REPORT.md](V0_1_BAYESIAN_PREDICTION_EVAL_REPORT.md)）、长期架构定位（[BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md](../BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md)）  
> 编写角色：Tech Lead（算法设计、动力学公式、数据结构与接口签名冻结）

---

## 1. `v0.2` 目标与职责边界

`v0.2` 构建独立于具体轨迹规划器的 **Layer 2 交互安全约束层**，消费 Layer 1 输出的 `AgentPrediction` 契约，输出：
1. **多模态时序占用管（`Mode-conditioned Occupancy Tube`）**：彻底替代原始 `GMM_Model` 的峰值归一化单矩形（根除 `G1-04`/`G1-08`/`G1-11`），按模式保留空间分离拓扑与 $x\text{–}y$ 协方差方向，并可追溯预测/定位/模型膨胀来源；
2. **49 t 单铰接半挂卡车双刚体几何、运动学/动力学模型与动态扫掠包络**：覆盖挂车内轮差、外摆、路沿侵入、60–80 km/h 横向动力学与低附着制动可行性；
3. **规划器可消费的交互安全评估接口（`InteractionSafetyReport`）**：输出牵引车/挂车双刚体与周边车辆多模态占用管的精确碰撞判定、最小间距、最早冲突时刻与安全速度上限，为 `v1.0` 对接 Dynamic MINCO / OT-MPC / GaeaRT Safety Manager 做好接口准备。

> **参数标定声明**：本版 `TruckGeometryConfig` / `TruckDynamicsConfig` 提供标准国产 49 t（6×4 牵引车 7.5 m + 3 轴半挂车 13.0 m，总长 ~20.5 m）工程参考初值，并显式标注 `calibration_source="engineering_reference_pending_oem"`；所有几何/质量/惯量参数均通过显式配置注入，后续接入真实 OEM 实车参数无需改动算法代码。

---

## 2. Layer 2-A：多模态时序占用管（`isa_mpc/occupancy/`）

### 2.1 数学构造（按模式独立保留拓扑）
对于每辆周边车 $i$ 的每个有效预测模式 $m$（包含分歧时 `auxiliary_imm_modes` 中的独立 IMM 模式，且满足 $p_{i,m} \ge p_{\min}$）：
1. **过期与无效门禁（Fail-Closed）**：若 `prediction.prediction_status == INVALID` 或 `prediction.is_expired(now)`，拒绝消费并显式抛出/标记过期错误，绝不静默复用过期占用。
2. **车体定向轮廓 + 置信椭圆 Minkowski 膨胀**：
   - 在预测时刻 $t_h$，提取 2D 位置均值 $\mu_h \in \mathbb{R}^2$、速度航向 $\theta_h = \text{atan2}(v_y, v_x)$ 与完整 $2\times 2$ 位置协方差 $\Sigma_h$（保留 $x\text{–}y$ 交叉项）；
   - 对 $\Sigma_h = V \Lambda V^\top$ 做特征分解，在给定置信分位 $\chi^2_2(\alpha) = -2\ln(1-\alpha)$ 下生成 $K$-边形（默认 8 边形）不确定性椭圆，叠加可追溯的标量裕度 $r_{\text{margin}} = m_{\text{loc}} + m_{\text{model}} + m_{\text{pred\_extra}}$；
   - 与旋转后的车体矩形做 2D 凸包（Minkowski 和），得到时刻 $t_h$ 的紧凑凸多边形 $\mathcal{O}_{i,m}(t_h)$；
   - 进一步对相邻步 $[t_h, t_{h+1}]$ 取凸包 $\text{Conv}(\mathcal{O}_{i,m}(t_h) \cup \mathcal{O}_{i,m}(t_{h+1}))$，避免离散采样步间“穿模”。
3. **预切入保护（吸取 `v0.1` 消融洞察）**：对处于 `OK` 状态但仅含单模态紧协方差的邻道车辆，可选叠加显式可追溯的侧向意图裕度，降低切入前夕的 False-safe。
4. **精确几何碰撞与距离**：使用 2D 凸多边形 **Separating Axis Theorem (SAT)** 判定相交，并计算精确点到边最小欧氏距离（不依赖轴对齐矩形近似）。

---

## 3. Layer 2-B：49 t 半挂卡车双刚体几何、动力学与动态扫掠包络（`isa_mpc/truck/`）

### 3.1 双刚体单铰接几何（`geometry.py`）
以牵引车后驱动轴中心为参考点 $(x_1, y_1)$、牵引车航向 $\psi_1$、挂车航向 $\psi_2$、铰接角 $\gamma = \text{wrap}(\psi_1 - \psi_2)$：
- **鞍座（牵引销）世界坐标**：
  $$p_{\text{hitch}} = \begin{bmatrix} x_1 \\ y_1 \end{bmatrix} + l_h \begin{bmatrix} \cos\psi_1 \\ \sin\psi_1 \end{bmatrix}$$
  （$l_h$ 为鞍座相对牵引车后轴中心的纵向有符号偏移，前向为正，典型值 $+0.35\text{ m}$）
- **挂车轴组参考点世界坐标**：
  $$p_{\text{trailer}} = p_{\text{hitch}} - L_2 \begin{bmatrix} \cos\psi_2 \\ \sin\psi_2 \end{bmatrix}$$
  （$L_2$ 为牵引销到挂车轴组中心的有效轴距，典型值 $8.2\text{ m}$）
- 牵引车车身轮廓与挂车车身轮廓分别按各自参考点、前后悬与车宽生成 4 顶点有向多边形 $\mathcal{E}_{\text{tractor}}(t)$ 与 $\mathcal{E}_{\text{trailer}}(t)$。

### 3.2 两层车辆模型（`articulated_model.py`）

1. **第一层：单铰接运动学模型（`KinematicArticulatedModel`）**（用于低/中速路口转弯、内轮差、外摆、几何单测与初始化）：
   $$\dot{x}_1 = v \cos\psi_1, \quad \dot{y}_1 = v \sin\psi_1, \quad \dot{\psi}_1 = \frac{v}{L_1}\tan\delta$$
   $$\dot{\psi}_2 = \frac{v}{L_2}\sin(\psi_1 - \psi_2) - \frac{l_h}{L_2}\dot{\psi}_1 \cos(\psi_1 - \psi_2)$$
   采用 RK4 离散积分；低速 90° 转弯时自然产生真实的**挂车内轮差（off-tracking）**与**挂车尾部外摆（tail swing-out）**。

2. **第二层：60–80 km/h 单铰接横向/横摆动力学模型（`DynamicArticulatedModel`）**：
   状态向量 $[x_1, y_1, \psi_1, \psi_2, v_x, v_{y1}, r_1, r_2, \delta]$，纳入：
   - 牵引车质量 $m_1$（~10 t）、满载挂车质量 $m_2$（~39 t，总重 49 t）及各自横摆转动惯量 $I_{z1}, I_{z2}$；
   - 三组轮胎（牵引车前轴、牵引车驱动轴、挂车轴组）带路面附着系数 $\mu$ 饱和的侧偏力模型 $F_y(\alpha) = -\mu F_z \tanh\!\left(\frac{C_\alpha \alpha}{\mu F_z}\right)$；
   - 鞍座铰接横向约束耦合与一阶转向执行器滞后 $\dot{\delta} = (\delta_{\text{cmd}} - \delta)/\tau_\delta$；
   - 动力学可行性门禁 `check_dynamic_feasibility()`：显式检查铰接角上限（随车速收紧）、牵引车/挂车横向加速度上限（随路面附着 $\mu$ 缩放）、横摆角速度上限、折头（jackknife）发散判据及附着受限最小制动距离。

### 3.3 动态扫掠包络与交互安全约束层（`swept_envelope.py`）
- 对规划轨迹每一时刻 $t$ 输出双刚体瞬时轮廓 + 相邻时刻 $[t, t+1]$ 连续扫掠凸包 $\mathcal{E}_{\text{tractor}}^{\text{swept}}(t) \cup \mathcal{E}_{\text{trailer}}^{\text{swept}}(t)$；
- 内置三大核心专项校验：
  1. **内轮差（Off-tracking）与挂车外摆（Swing-out）量化**；
  2. **路沿侵入检测（Curb Intrusion）**：同时检测牵引车与挂车扫掠包络是否越过道路左右边界；
  3. **多模态交互安全约束评估（`evaluate_interaction_safety`）**：对每辆周边车、每个模式计算牵引车/挂车与 `SafetyOccupancy` 的碰撞状态、最小欧氏间距、最早冲突时刻、动态制动安全距离与保守速度上限。

---

## 4. 文件落点与验收门禁

```text
isa_mpc/
├── occupancy/
│   ├── __init__.py
│   ├── polygon_occupancy.py       # 凸多边形工具、置信椭圆、Minkowski 凸包、SAT 碰撞/距离、连续扫掠
│   └── multimodal_occupancy.py    # MultiModalOccupancyBuilder (AgentPrediction -> list[SafetyOccupancy])
├── truck/
│   ├── __init__.py
│   ├── geometry.py                # TruckGeometryConfig, ArticulatedPose, 牵引车/挂车双刚体多边形
│   ├── articulated_model.py       # KinematicArticulatedModel + DynamicArticulatedModel (49t, 60-80 km/h)
│   └── swept_envelope.py          # SweptEnvelopeBuilder, 路沿侵入检测, InteractionSafetyEvaluator
├── eval/
│   └── v0_2_safety_benchmark.py   # 双模态拓扑对比 + 卡车专项场景(切入/急刹/路口转弯/高速弯道/低附着)
└── tests/
    ├── test_multimodal_occupancy.py
    ├── test_truck_geometry_and_kinematics.py
    └── test_truck_dynamics_and_safety.py
```

**`v0.2` 签收门禁**：
- [ ] 多模态占用测试证明：双模态分离场景下严格输出 2 个独立多边形管，**保留中间安全通道**（相比单 AABB 大幅降低无效封堵面积）；
- [ ] 过期/非法 `AgentPrediction` 严格 fail-closed 拦截；
- [ ] 49 t 半挂卡车 90° 路口转弯测试实证真实挂车内轮差（> 2 m）与尾部外摆，路沿侵入零漏检；
- [ ] 60–80 km/h 高速弯道与低附着（$\mu=0.35$）测试验证动力学模型侧向力饱和、制动可行性与碰撞检测一致性；
- [ ] 全部 `v0.1 + v0.2` `pytest` 100% 通过，`Implementation/` 保持零改动。
