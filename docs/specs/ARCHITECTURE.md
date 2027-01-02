# L4 自动驾驶 Bayesian Interaction Prediction & Safety Constraint Framework 架构说明

- **目标车型定位**：L4 单刚体乘用车（参考配置：`4.80 m × 1.90 m`，轴距 `2.85 m`，整备质量 `1850 kg`，`0–120 km/h`，全参数可配置替换）
- **核心特点**：**核心算法完全不依赖神经网络**（零 PyTorch/TensorFlow 依赖，C++17 侧零第三方依赖），预留标准 `NeuralPredictorAdapter` 接口以支持外部 NN 主预测 + Bayesian IMM 互备与分歧检测。

---

## 一、Python / C++17 1:1 镜像目录结构

```text
.
├── Makefile                                  # 一键 make build-cpp / make test-cpp / make test-py / make test
├── pyproject.toml                            # 标准 Python 包与 pytest 零配置入口
├── python/isa_mpc/                           # Python 科研与参考实现核心库
│   ├── core/                                 # contracts.py, config.py
│   ├── prediction/                           # imm_filter, dynamics, dual_path_engine, disagreement,
│   │                                         # reachable_fallback, counterfactual_interaction, calibration, parameter_sampling
│   ├── occupancy/                            # polygon_occupancy.py, multimodal_occupancy.py
│   ├── ego/                                  # geometry.py, vehicle_model.py, swept_envelope.py
│   ├── integration/                          # minco_adapter, otmpc_adapter, safety_manager, golden_vectors
│   └── datasets/                             # highd.py, nuplan_db.py, nuplan_map.py, synthetic.py
├── cpp/                                      # C++17 生产级核心库（与 python/isa_mpc 1:1 镜像分层）
│   ├── CMakeLists.txt
│   ├── include/isa_mpc/
│   │   ├── core/math_types.hpp
│   │   ├── prediction/imm_filter.hpp
│   │   ├── occupancy/polygon_occupancy.hpp
│   │   ├── ego/ego_model.hpp
│   │   └── integration/planning_integration.hpp
│   ├── src/{prediction,occupancy,ego,integration}/*.cpp
│   ├── tests/test_golden_parity.cpp          # 22 项 Python <-> C++17 黄金向量自动对拍
│   └── bench/bench_realtime.cpp              # 多车 OpenMP 实时性与 nuPlan 压测
├── benchmarks/                               # 离线消融、9 场景回归与真实 nuPlan 评测脚本
├── tests/                                    # 统一 Python 自动化测试套件（33 项）
├── docs/
│   ├── specs/                                # 架构文档与各版本技术规格
│   ├── reports/                              # G1 审查、v0.1–v1.0、nuPlan 与 C++17 验收报告
│   ├── results/                              # 原始基准 JSON 与 C++17 黄金测试向量
│   └── archive/                              # 早期历史规划文档归档
├── Implementation/                           # 原论文 ISA-MPC / SC-MPC 基线（冻结，零改动）
└── reproduction/                             # G0 原始实验复现归档
```

---

## 二、三层解耦职责

```mermaid
flowchart LR
  subgraph L1["Layer 1 · Prediction (core + prediction)"]
    IMM["7 模态 Bayesian IMM<br/>+ 矢量地图先验 & 温度校准"]
    NN["可选外部 NN 适配器"]
    DM["分歧检测 / 可达集兜底"]
    CF["反事实条件交互预测<br/>P(X_other | X_hist, X_ego)"]
    IMM --> DM --> CF
    NN -.-> DM
  end

  subgraph L2["Layer 2 · Safety Representation (occupancy + ego)"]
    MO["多模态时序占用管道<br/>(保留分离拓扑)"]
    EGO["单刚体乘用车几何<br/>运动学/动力学自行车模型"]
    ENV["连续扫掠包络 &<br/>Broad-phase AABB + SAT"]
    MO --> ENV
    EGO --> ENV
  end

  subgraph L3["Layer 3 · Planning Integration (integration)"]
    MINCO["Dynamic MINCO 约束适配器"]
    OT["OT-MPC 附着受限修正"]
    SM["GaeaRT Safety Manager<br/>(100 ms 看门狗 + MRM 门禁)"]
    MINCO --> OT --> SM
  end

  L1 --> L2 --> L3
```

---

## 三、快速验证命令

```bash
# 一键编译并运行 C++17 黄金对拍 + 全量 33 项 Python 自动化测试
make test

# 仅跑 C++17 构建与对拍 / 实时压测
make test-cpp
make bench-cpp

# 仅跑 Python 测试
make test-py
```
