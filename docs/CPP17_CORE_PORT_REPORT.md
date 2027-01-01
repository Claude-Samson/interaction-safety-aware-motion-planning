# C++17 车端核心库移植、黄金向量数值对拍与实时压测报告

- **里程碑**：Wave 9 — C++17 Production Core Port（零第三方依赖 + OpenMP 多车并行）
- **编译环境**：Ubuntu 宿主机 `g++ 13.3.0`、`-std=c++17 -O3 -Wall -Wextra -Wpedantic`、`CMake 3.28.3`、`OpenMP`（16 核 CPU）
- **工程与数据归档**：
  - 构建配置：[CMakeLists.txt](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/CMakeLists.txt)
  - 头文件与实现：[math_types.hpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/include/isa_mpc/math_types.hpp)、[imm_filter.cpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/src/imm_filter.cpp)、[polygon_occupancy.cpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/src/polygon_occupancy.cpp)、[ego_model.cpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/src/ego_model.cpp)、[planning_integration.cpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/src/planning_integration.cpp)
  - 黄金向量自动对拍测试：[test_golden_parity.cpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/tests/test_golden_parity.cpp)
  - 实时性能基准程序：[bench_realtime.cpp](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/cpp/bench/bench_realtime.cpp)
  - 基准原始 JSON：[cpp17_benchmark_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/cpp17_benchmark_results.json)
- **原始基线保护**：`Implementation/` 相对 `3c72e024` 保持 **0 行改动**
- **综合验收结论**：**PASS（零外部 C++ 依赖一次编译通过，22/22 黄金向量数值误差全部达到 JSON 舍入级 `<= 4.9e-7`，真实 nuPlan 24 场景全链路 P95 从 Python 的 `319.7 ms` 压至 `2.918 ms`，提速 `109.6×`）**

---

## 1. C++17 核心库架构特性

- **零第三方依赖**：仅依赖标准 C++17 STL 与可选 OpenMP（无 Eigen / CasADi / Boost 外部依赖，便于直接编译集成至车端 Linux / QNX / Orin 平台）；
- **热路径零堆分配定长线性代数**：`Vec2/3/6`、`Mat2/3/6`、`Mat3x6/6x3` 全栈上 `std::array` 布局，内置 3×3 解析 Cholesky 求解与对数似然、2×2 解析对称特征分解、快速 Cholesky 预检 + 循环 Jacobi 对称正定保障；
- **确定性 OpenMP 多车并行**：`run_multi_agent_layer1_layer2` 并行调度各周边车辆的 Layer 1 IMM 与 Layer 2 多模态占用生成，并在合并阶段保持确定性 Agent 顺序，实测 12 车并行与单线程数值差异严格为 **`0.00e+00`**。

---

## 2. Python ↔ C++17 黄金测试向量逐项对拍（22/22 PASS）

对照冻结的 [v1_0_cpp17_golden_vectors.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/v1_0_cpp17_golden_vectors.json)（验收红线 `atol = 1e-6`）：

| 模块 | 对拍项 | Python 黄金参考值 | C++17 实测值 | 绝对误差 | 结论 |
|---|---|---:|---:|---:|---|
| Layer 1 IMM | `lane_keeping` 概率 | `0.59910441` | `0.59910441` | `3.08e-11` | **PASS** |
| Layer 1 IMM | `lane_change_left` 概率 | `0.06476289` | `0.06476289` | `3.64e-09` | **PASS** |
| Layer 1 IMM | `lane_change_right` 概率 | `0.06784763` | `0.06784763` | `1.37e-09` | **PASS** |
| Layer 1 IMM | `acceleration` 概率 | `0.11766700` | `0.11766700` | `2.58e-10` | **PASS** |
| Layer 1 IMM | `deceleration` 概率 | `0.07273501` | `0.07273501` | `4.66e-09` | **PASS** |
| Layer 1 IMM | `yielding` 概率 | `0.07625099` | `0.07625099` | `3.34e-09` | **PASS** |
| Layer 1 IMM | `unknown_ood` 概率 | `0.00163206` | `0.00163206` | `3.98e-09` | **PASS** |
| Layer 1 IMM | MAP 终点 `(x, y)` | `(110.607536, 4.373129)` | `(110.60753624, 4.37312932)` | `<= 3.16e-07` | **PASS** |
| Layer 2 SAT | 定向框精确距离 | `4.24898307 m` | `4.24898307 m` | `2.58e-09` | **PASS** |
| Layer 2 占用 | 有效管道数 & `t=0` 14 顶点 | `5` 管道 / 14 顶点 | `5` 管道 / 14 顶点 | `max 4.83e-07` | **PASS** |
| Layer 2 运动学 | 转弯终态 `(x, y, psi)` | `(5.715174, 1.574223, 0.537562)` | `(5.71517408, 1.57422284, 0.53756194)` | `<= 1.55e-07` | **PASS** |
| Layer 2 动力学 | 100 km/h 弯道 `(x, y, psi, vx, ay)` | `(27.777100, 2.237379, 0.054219, 27.78, 1.776174)` | `(27.77710042, 2.23737861, 0.05421913, 27.78, 1.77617449)` | `<= 4.87e-07` | **PASS** |
| Layer 3 仲裁 | 标准安全仲裁 | `execute_nominal, mrm=false, healthy=true` | 完全一致 | `0` | **PASS** |
| OpenMP 并行 | 12 车并行 vs 单线程 | — | 最大概率差 `0.00e+00` | `0.00e+00` | **PASS** |

---

## 3. 实时性能压测结果（目标：12 车全链路 `< 15 ms`）

数据来源：[cpp17_benchmark_results.json](file:///home/xfyai/workspace/projects/interaction-safety-aware-motion-planning/docs/cpp17_benchmark_results.json)。

### 3.1 真实 `nuPlan v1.1 mini` 24 场景同口径对比（Python vs C++17）

在完全相同的 24 个真实 nuPlan 多车场景上运行端到端 Layer 1 → Layer 2 → Layer 3（注：C++17 侧为纯 IMM 满模态，平均 **`44.67` 条占用管道/场景**，负载较 Python 端 `16.67` 条管道重 **2.7×**，成绩更加保守严苛）：

| 实现方案 | 场景数 | 平均管道数 | L1 P50 (ms) | L2 P50 (ms) | L3 P50 (ms) | **Total P50 (ms)** | **Total P95 (ms)** | **Total Max (ms)** | `< 15 ms` 达标率 | `< 100 ms` 达标率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Python 3.10.12（Wave 8 实测） | 24 | 16.67 | 87.385 | 36.684 | 54.436 | 172.827 | 319.727 | 377.648 | 0.0% | 20.8% |
| **C++17 单线程（`-O3`）** | 24 | 44.67 | **0.246** | **0.842** | **1.466** | **2.511** | **3.623** | **3.811** | **100.0%** | **100.0%** |
| **C++17 OpenMP 并行（16T）** | 24 | 44.67 | **0.059** | **0.178** | **1.771** | **2.013** | **2.918** | **3.087** | **100.0%** | **100.0%** |

- **真实加速比**：相对 Python 端，C++17 OpenMP 在 24 个真实 nuPlan 场景上实现 **P50 提速 `85.8×`、P95 提速 `109.6×`、Max 提速 `122.3×`**，所有 24 个真实密集场景均在 **`3.1 ms`** 内完成全链路闭环仲裁（远优于 `15 ms` 严苛目标与 `100 ms` 10 Hz 周期预算，已可支持 `100–300 Hz` 高频安全监控！）。

### 3.2 多车高压扩展性（满载 5 modes/agent，15 步预测，Layer 1+2+3 全链路）

| 周边车辆数 `N` | 占用管道数 | 单线程 Total P50 (ms) | 单线程 Total P95 (ms) | OpenMP L1 P50 (ms) | OpenMP L2 P50 (ms) | OpenMP L3 P50 (ms) | **OpenMP Total P50 (ms)** | **OpenMP Total P95 (ms)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `N=1` | 5 | 0.300 | 0.324 | 0.031 | 0.095 | 0.173 | **0.301** | **0.329** |
| `N=5` | 25 | 1.296 | 1.321 | 0.048 | 0.152 | 0.726 | **0.928** | **1.738** |
| `N=10` | 50 | 2.465 | 3.285 | 0.066 | 0.212 | 1.319 | **1.595** | **1.712** |
| **`N=12`** | **60** | **2.944** | **3.319** | **0.068** | **0.214** | **1.555** | **1.835** | **1.932** |
| `N=20` | 100 | 4.688 | 4.787 | 0.446 | 0.469 | 2.491 | **3.682** | **11.926** |

---

## 4. 一键构建与 CI 复现命令

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
./cpp/build/bench_realtime
```
