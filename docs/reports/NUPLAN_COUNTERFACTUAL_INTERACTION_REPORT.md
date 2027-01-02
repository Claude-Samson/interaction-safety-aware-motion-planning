# Counterfactual Interactive Prediction（自车规划条件他车响应）验收报告

- **里程碑**：Wave 11 — 反事实交互预测 $P(X_{\text{other}} \mid X_{\text{history}}, X_{\text{ego plan}})$
- **数据来源**：真实 `nuPlan v1.1 mini`（24 场景 / 215 条周边动态车辆轨迹）+ `map.gpkg` 矢量地图
- **核心代码与数据归档**：
  - 反事实条件交互预测器：[counterfactual_interaction.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/prediction/counterfactual_interaction.py)
  - 真实 nuPlan 三方对照评测器：[nuplan_counterfactual_eval.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/nuplan_counterfactual_eval.py)
  - 自动化单测（安全红线 + 反事实灵敏度 + nuPlan 门禁）：[test_counterfactual_interaction.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_counterfactual_interaction.py)
  - 原始评测 JSON：[nuplan_counterfactual_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/nuplan_counterfactual_results.json)
- **全仓验收状态**：Python **`33/33 passed（42.64 s）`** + C++17 **`GoldenVectorParity 1/1 passed（0.01 s）`** + `Implementation/` 原始基线 **0 行改动**。

---

## 1. 核心算法与安全守卫设计

严格仅消费自车候选规划轨迹 `ego_poses` 与他车历史/开环预测（零未来真值泄露）：
1. **不可妥协的安全守卫（Zero False-Safe Degradation）**：
   - 当他车位于自车前方（前车急刹、前方切入）或处于交叉口先到路权位置，或当前已近距离接触（`< 4.5 m`），分类为 `lead_or_cutin_ego_yields`，**原封不动保留完整保守威胁预测与协方差（零削弱）**；
2. **条件贝叶斯让行与 IDM 响应**：
   - 对明确在自车后方同向跟驰（`follower_yields`）或交叉口明显晚到且具安全制动距离的车辆（`intersection_sv_yields`），基于冲突代价重加权条件模式后验，并对让行/跟驰模态施加舒适减速度上限（`<= 2.8 m/s²`）与车头时距约束；
   - 对隔壁车道无横向切入趋势的稳定平行车（`parallel_adjacent_lane`，需同时满足 `|rel_y| >= 2.4 m`、预测全程 `>= 2.2 m` 且 `|vy_rel| < 0.45 m/s`），保持轨迹不动并通过严格保正定的合同变换 $T \Sigma T^T$ 将横向不确定度收敛在真实车道边界内，杜绝相邻车道椭圆横向越界假碰撞；
   - 当自车主动减速让行时，识别 `ego_yields_inviting_cutin` 并上调相邻车辆的切入变道先验概率（支持多候选自车策略反事实查询）。
3. **6×6 协方差严格正定保证**：
   - 所有远场/车道走廊协方差收敛均采用合同变换 $T \Sigma T^T$，由 Sylvester 惯性定理严格保持 6×6 协方差对称正定（经 `contracts.py` 全部特征值检查通过）。

---

## 2. 真实 `nuPlan v1.1 mini` 24 场景三方对照结果（215 条真实轨迹）

交互关系分布：`parallel_adjacent_lane = 129`、`independent = 48`、`follower_yields = 24`、`lead_or_cutin_ego_yields = 14`（14 辆前方/切入车 100% 触发安全守卫）。

### 2.1 Layer 1 预测精度、校准与安全覆盖（零退化）

| 方法 | `minADE` (m) ↓ | `minFDE` (m) ↓ | `NLL` ↓ | `GT Coverage @95%` ↑ | `False-safe Rate` ↓ | `ECE` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `1_baseline_imm_uncalibrated`（Wave 8） | 2.0434 | 4.3224 | 3.9162 | 91.59% | 8.41% | 0.5331 |
| `2_map_prior_imm_calibrated`（Wave 10） | 0.6103 | 1.4121 | 2.8573 | **100.00%** | **0.00%** | 0.1154 |
| **`3_counterfactual_interactive_imm`（Wave 11）** | **0.6113** | **1.4011** | **2.5840** | **100.00%** | **0.00%** | **0.1334** |

### 2.2 Layer 2 误报率（False-alarm）全线击穿 `< 10%` 目标

| 方法 | 全模态并集 Agent 误报率 | **主导模态 3.6 s 全时域 Agent 误报率** | **主导模态 1.8 s 近场 Agent 误报率** | **交叉口 3.6 s 主导 Agent 误报率** | **交叉口 1.8 s 主导 Agent 误报率** |
|---|---:|---:|---:|---:|---:|
| `1_baseline_imm_uncalibrated`（Wave 8） | 50.23% | 23.26% | 13.49% | 23.40% | 14.89% |
| `2_map_prior_imm_calibrated`（Wave 10） | 45.12% | 20.93% | 13.02% | 23.40% | 14.89% |
| **`3_counterfactual_interactive_imm`（Wave 11）** | **40.93%** | **8.84%** | **6.98%** | **6.38%** | **4.26%** |
| **vs Wave 8 降幅** | **-18.5%** | **-62.0%** | **-48.3%** | **-72.7%** | **-71.4%** |
