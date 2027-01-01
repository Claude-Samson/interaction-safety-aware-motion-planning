# `v0.2 — Interaction Safety Layer` 验收与卡车专项场景评测报告

> 日期：2027-01-01  
> 版本：`v0.2 — Interaction Safety Layer`（Layer 2-A 多模态时序占用管 + Layer 2-B 49 t 半挂卡车双刚体几何/动力学与动态扫掠包络）  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 分支：`feat/isa-mpc-original-reproduction`  
> 规格依据：[V0_2_INTERACTION_SAFETY_LAYER_SPEC.md](V0_2_INTERACTION_SAFETY_LAYER_SPEC.md)  
> 原始基线保护：`git diff 3c72e024..HEAD -- Implementation/` = **0 行**  
> 原始基准 JSON：[v0_2_safety_benchmark_results.json](v0_2_safety_benchmark_results.json)  
> **门禁裁决：`v0.2` 验收通过（全量 21/21 单元测试全绿，多模态拓扑、49 t 内轮差/外摆/路沿侵入、72 km/h 干湿路面动力学与 70 km/h 高速切入安全评估全部实证通过）**

---

## 1. 核心交付模块（Tech Lead 亲写）

| 子层 | 文件落点 | 核心能力 |
|---|---|---|
| **Layer 2-A：多模态时序占用管** | `isa_mpc/occupancy/{polygon_occupancy,multimodal_occupancy}.py` | 2D 凸包 + 置信椭圆外接 Minkowski 膨胀 + 相邻步连续扫掠凸包 + SAT 精确相交与最小欧氏距离；按模式独立输出 `SafetyOccupancy` 管（彻底消除单 AABB 拓扑坍塌）；分歧时保留独立 `auxiliary_imm_modes` 管；对 `INVALID` 与过期预测严格 fail-closed 拦截 |
| **Layer 2-B：49 t 半挂卡车几何与双层动力学** | `isa_mpc/truck/{geometry,articulated_model}.py` | 显式参数化 49 t（7.5 m 牵引车 + 13.0 m 半挂车，标注 `engineering_reference_pending_oem`）；Tier 1 RK4 单铰接运动学模型（内轮差、外摆）；Tier 2 60–80 km/h 3-DOF 耦合牛顿-欧拉横摆/侧向动力学（含路面附着 $\mu$ 饱和轮胎侧偏力、鞍座耦合力、转向滞后与制动可行性检查） |
| **Layer 2-B：动态扫掠包络与交互安全评估** | `isa_mpc/truck/swept_envelope.py` | 输出牵引车/挂车瞬时轮廓 + $[t, t+1]$ 连续扫掠凸包；量化真实弯道内轮差与纯后悬外摆；检测牵引车/挂车路沿侵入；提供规划器可消费的 `InteractionSafetyEvaluator`（冲突车/模式/车体部位、最早冲突时刻、最小间距、动力学可行性与推荐最高安全车速） |
| **测试与专项场景基准** | `isa_mpc/tests/test_{multimodal_occupancy,truck_geometry_and_kinematics,truck_dynamics_and_safety}.py`, `isa_mpc/eval/v0_2_safety_benchmark.py` | 覆盖多模态拓扑、过期拦截、90° 路口转弯内轮差路沿侵入、72 km/h 干/湿路面弯道动力学、70 km/h 切入端到端测试与 1–20 车扩展性耗时 |

---

## 2. 宿主机 `isa-mpc-py310` 独立复验结果

### 2.1 全量单元测试（`v0.1` 14 项 + `v0.2` 7 项 = 21 / 21 PASSED）

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python -m pytest -v isa_mpc/tests/
# 结果：21 passed in 19.40s（0 failures, 0 warnings）
```

### 2.2 卡车专项与多模态占用基准实测（来源：[v0_2_safety_benchmark_results.json](v0_2_safety_benchmark_results.json)）

| 专项场景 | 关键实测指标 | 结论 |
|---|---|---|
| **1. 双模态占用管 vs 传统单 AABB**（车道 1 vs 车道 3 分离双模态） | 2 个独立多边形管总面积 **`133.27 m²`**，传统单 AABB 坍塌面积 **`185.47 m²`**（**1.39× 面积虚增**）；中间车道（Lane 2）保持完全可通行（最小距离 > 0.5 m） | 根除 `G1-11` 多模态拓扑坍塌，避免无效封路 |
| **2. 49 t 半挂卡车 90° 城市路口转弯**（$v=5\text{ m/s}$, $R\approx 11.2\text{ m}$） | 最大铰接角 **`40.56°`**；真实弯道内轮差 **`3.01 m`**；纯后悬尾部外摆 **`0.39 m`**；内弯顶点路沿岛测试：**`tractor_intruded=False`、`trailer_intruded=True`** | 实证仅建牵引车或单刚体会漏检内轮差刮擦，双刚体扫掠包络零漏检 |
| **3. 72 km/h（20 m/s）连续高速弯道动力学**（$\delta=0.012\text{ rad}$, $R\approx 180\text{ m}$） | **干路面（$\mu=0.85$）**：`feasible=True`，牵引车 $a_y=2.25\text{ m/s}^2$、挂车 $a_y=2.17\text{ m/s}^2$（上限 $3.75$），最小制动距离 **`43.36 m`**；<br>**低附着（$\mu=0.30$）**：`feasible=False`（牵引车 $2.23 > 1.32$、挂车 $2.10 > 1.32\text{ m/s}^2$），最小制动距离翻倍至 **`86.95 m`** | 准确区分干/湿附着下的高速横向动力学与制动安全边界 |
| **4. 70 km/h（19.44 m/s）高速切入端到端（Layer 1 → Layer 2）** | 5 条独立 IMM 占用管均与卡车扫掠包络检出冲突：`is_safe=False`、`any_collision=True`、最早冲突时刻 **`0.96 s`**、推荐安全车速上限降至 **`1.68 m/s`**、路沿未侵入 | Layer 1 预测与 Layer 2 卡车安全评估链路贯通 |
| **5. 多 Agent 复杂度扩展性**（每车 2 模态 × 15 步，纯 Python 基准） | `N=1`: `69.0 ms`；`N=5`: `337.5 ms`；`N=10`: `659.4 ms`；`N=20`: `1284.6 ms` | 严格呈线性 $O(N\cdot M\cdot T)$ 增长（无笛卡尔积爆炸）；同时量化了纯 Python SAT 距离循环的耗时瓶颈，明确了 `v1.0` 落地 C++17 与粗筛 AABB + 精筛 SAT 的优化路径 |

---

## 3. `v0.2` 验收门禁核对

- [x] 多模态占用保留分离拓扑，中间安全通道无误封，相对单 AABB 降低约 28% 无效封堵面积；
- [x] 过期与 `INVALID` 预测严格 fail-closed 拦截；
- [x] 49 t 半挂卡车双刚体模型覆盖内轮差（3.01 m）、纯后悬外摆（0.39 m）与挂车路沿侵入零漏检；
- [x] 72 km/h 干/低附着弯道动力学与 70 km/h 切入端到端安全评估全部通过；
- [x] 21/21 `pytest` 全绿，`Implementation/` 原始基线零改动。

**签收结论：`v0.2 — Interaction Safety Layer` PASS。** 下一步可进入 **`v1.0 — Truck-aware Planning Integration`**（Phase 4 / G7–G8：构建面向 Dynamic MINCO / OT-MPC / GaeaRT Safety Manager 的标准规划接口适配器、运行时监控与 MRM 确定性降级仲裁、以及面向 C++17 落地的固定输入向量数值对拍与实时性能优化）。
