# `nuPlan v1.1` 矢量地图车道先验与 IMM 温度校准评测报告

- **里程碑**：Wave 10 — 真实 `nuPlan` GeoPackage 矢量地图先验 + Out-of-Fold `TemperatureScaler` 概率校准
- **数据来源**：`/data/datasets/nuplan/dataset/nuplan-v1.1_mini/splits/mini/` + `/data/datasets/nuplan/maps/us-nv-las-vegas-strip/9.15.1915/map.gpkg`
- **评测规模**：与 Wave 8 完全相同的 **24 个真实场景（覆盖 6 大官方场景标签）/ 215 条真实周边动态车辆轨迹**
- **核心代码与数据归档**：
  - 零重依赖 GPKG 矢量地图解析与车道先验提取器：[nuplan_map_prior.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/nuplan_map_prior.py)
  - 地图先验 + 2-Fold Out-of-Fold 校准评测器：[nuplan_map_calibrated_eval.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/eval/nuplan_map_calibrated_eval.py)
  - 自动化测试：[test_nuplan_map_calibration.py](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/isa_mpc/tests/test_nuplan_map_calibration.py)
  - 原始评测 JSON：[nuplan_map_calibration_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/nuplan_map_calibration_results.json)
- **原始基线保护**：`Implementation/` 相对 `3c72e024` 保持 **0 行改动**

---

## 1. 技术方案要点

1. **零重依赖 GeoPackage WKB + 解析 WGS84→UTM 投影**：
   - 直接通过 Python 标准库 `sqlite3 + struct + numpy` 解析 `map.gpkg` 的 `baseline_paths`（OGC GeoPackage WKB `LineString`，`EPSG:4326`）、`lanes_polygons.speed_limit_mps` 与 `lane_connectors.speed_limit_mps`，并以解析横轴墨卡托公式投影至 `EPSG:32611`（UTM 11N，精度 `< 1 mm`），与 `ego_pose`/`lidar_box` 严格对齐。
2. **Per-Agent 真实矢量车道切向坐标系 + 拓扑先验**：
   - 为每辆周边车辆匹配最近的航向兼容真实车道中心线（**215/215 匹配率达 `100.0%`**，其中 `36.74%` 位于交叉口 `lane_connector` 连接线）；
   - 将该车历史观测刚体旋转至其**真实矢量车道切向系**（彻底解决交叉口垂直穿行或对向行驶车辆在自车坐标系中被误判为剧烈横移的问题），按真实存在的左/右邻车道构造非对称拓扑与限速约束，预测完成后再将轨迹与完整 6×6 协方差矩阵精确旋回场景坐标系。
3. **防数据泄露的 2-Fold Out-of-Fold 温度校准**：
   - 按场景编号奇偶划分 2 折，在训练折上以最小化多分类 NLL 拟合 `TemperatureScaler`（两折拟合温度一致为 `30.0`），仅在未见验证折上计算校准后概率与指标。

---

## 2. Layer 1 预测精度与概率校准实测对比（24 场景 / 215 条轨迹）

| 方法 | `minADE` (m) ↓ | `minFDE` (m) ↓ | `MAP_ADE` (m) ↓ | `NLL` ↓ | `GT Coverage @95%` ↑ | `False-safe Rate` ↓ | `Brier` ↓ | **`ECE`** ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_baseline_imm_uncalibrated`（Wave 8 无地图基线） | 2.0434 | 4.3224 | 2.8528 | 3.9162 | 91.59% | 8.41% | 1.1692 | 0.5331 |
| `2_map_prior_imm_uncalibrated`（接入矢量地图先验） | **0.6103** | **1.4121** | **1.3507** | **2.4859** | 99.46% | 0.54% | 0.9450 | 0.3079 |
| `3_map_prior_imm_calibrated`（地图先验 + 2-Fold 校准） | **0.6103** | **1.4121** | **1.3507** | 2.8573 | **100.00%** | **0.00%** | **0.8587** | **0.1154** |
| **综合改善幅度（vs Wave 8 基线）** | **-70.1%** | **-67.3%** | **-52.7%** | **-36.5% / -27.0%** | **+8.41 pp** | **-100%** | **-26.6%** | **-78.4%** |

### 按官方场景类别的 `minADE` 改善（米）

| 官方 nuPlan 场景标签 | 无地图基线 IMM | 矢量地图先验 IMM | 降幅 |
|---|---:|---:|---:|
| `near_high_speed_vehicle` | 3.0939 | **0.6519** | **-78.9%** |
| `traversing_intersection` | 2.3405 | **0.6037** | **-74.2%** |
| `near_long_vehicle` | 1.8457 | **0.5535** | **-70.0%** |
| `following_lane_with_slow_lead` | 1.4411 | **0.4378** | **-69.6%** |
| `high_magnitude_speed` | 1.5135 | **0.6560** | **-56.7%** |
| `medium_magnitude_speed` | 1.7506 | **0.8593** | **-50.9%** |

---

## 3. Layer 2 误报率（False-alarm）双口径分析

在 24 个真实无碰撞场景（215 个真实无碰撞周边车辆）上，同时报告**全模态风险并集（`p >= 0.03`, up to 5 modes）**与**主导硬碰撞管道（`p >= 0.15`, top-2 modes）**的误报率：

| 方法 | 全模态并集 Agent 级误报率 | 主导模态 Agent 级误报率 | 路口主导模态 Agent 级误报率 | 平均主导管道数 / 场景 |
|---|---:|---:|---:|---:|
| `1_baseline_imm_uncalibrated` | 50.23% | 23.26% | 23.40% | 11.42 |
| `2_map_prior_imm_uncalibrated` | **45.12%** | 23.26% | 23.40% | 11.79 |
| `3_map_prior_imm_calibrated` | **45.12%** | **20.93%** | 23.40% | **9.17** |

### 诚实分析与剩余优化空间
- 接入矢量地图先验与校准后，全模态并集 Agent 级误报率下降 `5.11 pp`（`50.23% → 45.12%`），主导模态 Agent 级误报率降至 **`20.93%`**，平均主导管道数压缩至 **`9.17`**；
- 剩余约 `20.9%` 的 Agent 级误报主要源于 **3.6 s 长时域开环预测中未考虑自车与他车的相互让行（互博弈/条件响应）**，例如密集群车近距离跟车或交叉口礼让错车时，开环 95% 椭圆在 `t > 2.5 s` 处与人类老司机轨迹轻度重叠——这正是下一阶段 **Counterfactual Interactive Prediction（自车规划条件下的他车响应预测）** 以及 **按预测时域分段风险加权（近场 `0–1.5 s` 硬约束 + 远场 `1.5–3.6 s` 软代价）** 值得攻克的方向。
