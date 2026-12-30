# ISA-MPC 原始代码复现与半挂卡车适配开发路线

> 文档类型：分阶段研发计划 / Reproduction-first Engineering Roadmap  
> 建立日期：2026-12-30  
> 开发分支：\`feat/isa-mpc-original-reproduction\`  
> 仓库：[\`Claude-Samson/interaction-safety-aware-motion-planning\`](https://github.com/Claude-Samson/interaction-safety-aware-motion-planning)  
> 原始算法代码基线：\`3c72e0248cc16d40960692e456d3d5a30eeeb977\`  
> 本分支创建基线：\`main @ 190623bdf9668bb59f02d9b3553cc2c12609b0b7\`  
> 上位设计文档：[TRUCK_ADAPTATION_AND_DEVELOPMENT_PLAN.md](TRUCK_ADAPTATION_AND_DEVELOPMENT_PLAN.md)

---

## 0. 本轮开发决策

### 0.1 核心原则：先复现，再审查，再改造

本项目不从重构或算法升级开始。第一阶段必须先在独立开发分支上运行原作者提供的代码，建立可信的原始结果和运行环境基线。

严格执行以下顺序：

1. **G0 — 原始代码复现：** 不修改算法源码和 Notebook，先解决环境问题并逐个跑通 CASE 1–4。
2. **G1 — 原始实现只读审查：** 基于已跑通的结果审查数学实现、数值稳定性、随机采样、占用构造和 MPC 约束。
3. **G2 — 原始实现必要修复：** 每个问题单独修复、单独测试、单独提交，并保留原始结果作为对照。
4. **G3 — 模块化与契约冻结：** 将通过复现和审查的算法能力从 Notebook 中抽离。
5. **G4 — Bayesian IMM 与 NN 双通路：** 将 IMM 定位为独立的预测 fallback / consistency monitor。
6. **G5 — 多模态占用与安全约束：** 保留多模态拓扑和时间结构，输出规划器可消费的约束。
7. **G6 — 半挂卡车几何与动力学：** 建立牵引车—挂车单铰接模型和动态扫掠包络。
8. **G7 — 接入现有规划体系：** 对接 Dynamic MINCO、OT-MPC 和 GaeaRT Safety Manager。
9. **G8 — 场景回归与实时性验收：** 使用真实数据和专项场景验证安全性、有效性和计算性能。

**任何 G0 未通过的问题都不能通过“顺手改算法”绕过去。** 如果原始代码确实存在缺陷，应先记录失败现象、定位原因，再进入 G1/G2；不能把修改后的结果冒充原作者结果。

### 0.2 本轮明确不做的事情

- 不在 G0 阶段重写 IAIMM-KF、ISA-MPC、SC-MPC 或 Notebook。
- 不在尚未复现时修改 IMM 转移概率、协方差、似然函数或参数采样。
- 不提前把 GMM Occupancy 改成新占用算法。
- 不提前替换 IPOPT，也不以更换求解器掩盖原始求解失败。
- 不把乘用车模型通过修改车辆长度直接变成半挂卡车模型。
- 不新建一套与现有规划体系并行的完整 ISA-MPC 主规划器。
- 不在第一轮引入新的神经网络预测模型；本项目只适配已有 NN 输出，并保留可解释的 Bayesian fallback。

---

## 1. 分支与代码基线管理

### 1.1 分支策略

本开发工作位于独立分支：

- Branch：\`feat/isa-mpc-original-reproduction\`
- 起点：当前 \`main\`
- 起点 Commit：\`190623bdf9668bb59f02d9b3553cc2c12609b0b7\`

本分支创建时，当前 \`main\` 仅比原始代码基线多一份卡车适配分析文档；其父提交为原始代码基线 \`3c72e0248cc16d40960692e456d3d5a30eeeb977\`。因此应明确区分：

| 基线 | 用途 | 规则 |
|---|---|---|
| \`3c72e0248cc16d40960692e456d3d5a30eeeb977\` | 原作者算法源码与原始实验资产 | 作为不可覆盖的原始算法基线 |
| \`190623bdf9668bb59f02d9b3553cc2c12609b0b7\` | 当前文档与开发分支起点 | 包含原始代码及既有卡车适配分析文档 |
| \`feat/isa-mpc-original-reproduction\` | 本轮开发分支 | 只在门禁通过后逐步加入实现变更 |

既有分支 \`feat/isa-mpc-core-refactor\` 不作为本轮开发分支，也不应在本轮未经审查地合并或覆盖。

### 1.2 提交规则

- G0：只允许增加复现说明、环境记录和运行报告；不修改算法源码、实验 Notebook、输入数据和原始结果。
- G1：只提交审查报告，不修改被审查算法。
- G2 以后：一个问题一个修复提交；提交信息写明问题编号、修复范围和回归证据。
- 原始复现与修复后结果必须分别归档，禁止覆盖原始基线。
- 大型视频、数据集和重复生成的二进制结果不默认提交 Git；优先保存到实验归档目录或制品存储，并在仓库提交 manifest、摘要和哈希。

---

## 2. 仓库现状与实验入口

### 2.1 原始实验目录

| 实验 | 入口 | 实际内容 | 研发定位 |
|---|---|---|---|
| CASE 1 | [Implementation/CASE_1_ISAMPC_SIM/main.ipynb](Implementation/CASE_1_ISAMPC_SIM/main.ipynb) | ISA-MPC 完整多车仿真，包含周围车辆模式估计、预测、占用和自车规划 | 第一优先级，原始主链路 |
| CASE 2 | [Implementation/CASE_2_SCMPC_SIM/main.ipynb](Implementation/CASE_2_SCMPC_SIM/main.ipynb) | SC-MPC 对照实现，与 CASE 1 的交通场景具有可比性 | 第二优先级，算法对照 |
| CASE 3 | [Implementation/CASE_3_ISAMPC_SIM/main.ipynb](Implementation/CASE_3_ISAMPC_SIM/main.ipynb) | 人工驾驶车辆模型、制动/变道事件和不同 epsilon 的 ISA-MPC 对比 | 第三优先级，安全参数敏感性 |
| CASE 4 | [Implementation/CASE_4_ISAMPC_HDDATA_SIM/main.ipynb](Implementation/CASE_4_ISAMPC_HDDATA_SIM/main.ipynb) | HighD 真实交通轨迹上的预测与虚拟自车规划 | 第四优先级，真实轨迹离线验证 |

补充实验：

- [policy-vs-sequence-optimization](policy-vs-sequence-optimization)：MATLAB 版 Policy-based 与 Sequence-based Optimization 对比。它有独立的 MATLAB/CasADi 运行条件，不作为 Python CASE 1–4 的前置阻塞项。
- [README.md](README.md)：原论文、依赖和补充实验说明。

### 2.2 主要源码入口

| 文件 | 作用 | 当前阶段 |
|---|---|---|
| CASE 1/2/3/4 的 \`IAIMM_KF.py\` | IMM 状态估计、模式概率更新、预测和不确定性采样 | G0 原样运行；G1 只读审查 |
| CASE 1/3/4 的 \`ISA_MPC.py\` | GMM Occupancy、安全速度处理和 Moving-Target MPC | G0 原样运行；G1 只读审查 |
| CASE 2 的 \`SC_MPC.py\` | Scenario MPC 对照实现 | CASE 2 复现 |
| CASE 1/2/3 的 \`CAM.py\` | 特定车辆的恒加速度模型 | 对应实验复现 |
| CASE 3 的 \`Driver_Model.py\` | 人工驾驶车辆模型 | CASE 3 复现 |
| \`Initialization_EV.py\` / \`Initialization_SV.py\` | 自车和周围车辆初始化 | 对应实验复现 |

仓库目前以 Notebook 为主要实验入口；README 提示使用 CasADi 和 scikit-image 0.21.0，Notebook 元数据记录 Python 3.10.12。当前未发现统一的 Python 依赖锁文件和自动化测试入口。因此环境版本必须通过实际成功运行记录，不得凭空补齐或直接升级依赖。

---

## 3. G0 — 原始代码环境冻结与逐实验复现（最高优先级）

### 3.1 G0-0：运行前冻结

**目标：** 保证复现过程不会破坏仓库中已有的原始输入和结果。

执行要求：

1. 记录当前 Git branch、HEAD SHA 和工作区状态。
2. 记录四个 Notebook、核心 Python 文件、\`Model_Parameters.mat\` 和输入数据文件的 Git blob SHA。
3. 对原始实验目录创建只读备份或独立运行副本。
4. 每个 CASE 在单独的临时工作目录运行，Notebook 的当前工作目录指向对应实验副本。
5. 不在原始目录直接执行会写入文件的 Notebook。

**必须特别保护的输出：** CASE 1/2/3/4 Notebook 末尾均包含 \`np.save\`。这些语句会将结果写回当前工作目录，并可能覆盖仓库中已经跟踪的 \`.npy\` 文件。运行时必须在临时副本中执行，不能直接覆盖原始结果。

**G0-0 交付物：**

- 原始代码与数据文件 SHA 清单；
- 运行副本位置；
- 原始 Git 状态快照；
- 本次运行的唯一 run_id。

### 3.2 G0-1：Python 与求解器环境

**目标：** 在不修改算法代码的前提下建立可运行环境。

根据仓库现状，环境至少涉及：

| 组件 | 来源 / 要求 | 验证内容 |
|---|---|---|
| Python | Notebook metadata 为 3.10.12 | 记录实际解释器版本 |
| NumPy | 多个核心模块使用 | 导入、数组和线性代数运算 |
| SciPy | \`scipy.linalg\`、\`scipy.io.loadmat\`、概率分布等 | 导入、MAT 文件读取 |
| Matplotlib | Notebook 可视化与动画 | 静态绘图和 Notebook backend |
| CasADi | 原始优化建模依赖 | 导入、符号图构造 |
| IPOPT | CasADi 优化求解插件 | 最小 NLP 构造与求解 |
| scikit-image | README 明确指出 0.21.0 | \`skimage.measure.find_contours\` 可用 |
| Jupyter / IPython | 执行原始 Notebook | Notebook kernel 正常启动 |

求解器注意事项：

- 原始代码在 IPOPT options 中指定了 MA57。
- README 明确说明：没有 HSL/MA57 时，可以去掉 MA57 选项，IPOPT 使用默认线性求解器。
- 第一轮先验证当前环境是否具备 MA57；若不可用，记录为环境差异，再按照 README 的原始说明使用默认线性求解器完成基线运行。
- 不允许为了“跑通”而同时升级 CasADi、SciPy、NumPy 或修改优化模型。
- 记录 IPOPT 实际线性求解器、求解状态、迭代次数（若可获得）和求解耗时。

Notebook 使用了 Matplotlib backend magic。若远程服务器没有图形显示环境，应先解决 Jupyter/X11/headless backend 环境问题；不得把绘图环境故障误判为算法故障，也不得为了绕过问题直接改写原 Notebook。

**G0-1 验收：**

- 所有依赖可导入；
- \`Model_Parameters.mat\` 可以正常读取；
- CasADi 能构造原始优化问题；
- IPOPT 能完成最小测试问题；
- MA57 或默认线性求解器的实际配置有记录；
- 完整依赖版本清单可导出。

只有环境验收通过，才进入 CASE 1。

### 3.3 G0-2：CASE 1 — 原始 ISA-MPC 主实验

**目标：** 完整运行原作者的 ISA-MPC 多车交互仿真，建立第一份可信 baseline。

Notebook 已核实的关键配置：

| 参数 | 原始值 | 含义 |
|---|---:|---|
| \`Ts\` | 0.32 s | 仿真/预测离散周期 |
| \`N\` | 25 | 预测步数，名义预测时域约 8 s |
| \`K_N\` | 100 | 存储的仿真状态帧数 |
| 仿真循环 | 99 次更新 | \`for k in range(1, K_N)\` |
| 车辆数 | 6 | 1 辆 EV + 5 辆 SV |
| \`index_EV\` | 5 | 自车索引 |
| \`N_Lane\` | 3 | 三车道设定 |
| \`N_M\` | 7 | 周围车辆行为子模型数 |
| \`N_M_EV\` | 3 | 自车候选行为模式数 |
| \`K_sampling\` | 30 | 不确定性参数采样数 |
| \`epsilon\` | 0.8 | 原始安全占用参数 |
| 制动车辆 | SV3，索引 3 | 从仿真步 \`k >= 3\` 开始触发恒减速度模型 |
| 车辆几何 | 4.3 m × 1.8 m | 原始乘用车尺寸 |
| EV 初始速度 | 105 km/h | 原始场景设置 |

仿真循环从 1 到 99，因此不是 100 次状态更新；初始帧加 99 次更新，形成 100 帧状态序列。时间数组按 0.32 s 生成，最终记录约 31.68 s 的仿真区间。

运行顺序：

1. 导入依赖与原始模块。
2. 读取 \`Model_Parameters.mat\`。
3. 按 Notebook 原值建立车辆、车道、滤波器和 MPC 参数。
4. 初始化 5 辆周围车辆和 1 辆自车。
5. 原样执行 99 次多车优先级排序、IMM/KF 更新、模式预测、占用生成和 EV MPC。
6. 生成原始动画/图件。
7. 将结果写入独立运行目录，不写回仓库原始目录。

重点记录：

- 每个仿真步的执行状态；
- 每辆 SV 的激活模式与模式概率；
- 多模态预测轨迹和方差；
- 占用区域随时间的变化；
- EV 目标车道、参考速度、实际轨迹和控制量；
- IPOPT 求解成功/失败状态；
- 每步耗时、总耗时、P50/P95/P99 和最大耗时。

预期输出包括 Notebook 中已有的状态、速度、车道和时间数组，以及执行后的 Notebook、日志和可视化。模式概率、预测轨迹和占用数据如果原 Notebook 未持久化，应通过运行时归档或单独的诊断脚本保存；G0 不得为了保存数据而修改原算法代码。

**CASE 1 验收：**

- Notebook 所有必需单元执行完成；
- 99 次仿真更新均有明确执行记录；
- IPOPT 无未解释的失败或不可行状态；
- 自车和周围车辆状态序列长度为 100；
- 输出数组形状、单位和坐标系符合 Notebook 定义；
- 关键状态、轨迹和控制量无未解释的 NaN/Inf；
- 模式概率、协方差和占用输出完成基础数值检查；
- 关键图件成功生成；
- 原始代码、输入数据和仓库内已跟踪结果未被修改。

若原始算法在某一步求解失败，必须保留失败现场、输入和日志；不能跳过该帧后宣称 CASE 1 通过。

### 3.4 G0-3：CASE 2 — SC-MPC 对照实验

**目标：** 在同一套基础环境下跑通 Scenario MPC 对照实现，为后续比较提供可复现基准。

已核实的实验结构：

- Notebook 使用 \`SC_MPC.py\`，并复用 IAIMM-KF 预测流程。
- 基础离散周期为 0.32 s，预测步数为 25，仿真帧数为 100。
- 场景包含 6 辆车和与 CASE 1 对应的制动事件。
- Notebook 使用 \`K_SCMPC\` 相关参数调节场景占用。

运行要求：

1. 使用独立 CASE 2 工作副本。
2. 按原始 Notebook 参数运行，不把 CASE 1 参数直接复制覆盖 CASE 2。
3. 记录 SC-MPC 场景样本数、占用构造耗时、优化求解耗时和规划结果。
4. 保存自车轨迹、速度、车道、占用可视化和运行日志。
5. 在对比报告中明确 CASE 1 与 CASE 2 的配置差异，避免不公平比较。

**CASE 2 验收：** Notebook 完整运行；对照组关键输出可归档；任何与 CASE 1 不同的参数和数据均可追溯。

### 3.5 G0-4：CASE 3 — 安全参数与人工驾驶响应

**目标：** 复现论文中不同安全参数及人工驾驶车辆行为对规划结果的影响。

已核实的关键配置：

- 仿真帧数 100，更新循环 99 次；
- 离散周期 0.32 s，预测步数 25；
- \`epsilon\` 分别取 0.1、0.4、1.0；
- SV3 从 \`k >= 6\` 开始制动；
- SV4 从 \`k >= 11\` 开始由人工驾驶模型控制变道；
- Notebook 分别生成三组自车轨迹、速度和车道结果。

运行要求：

1. 原样执行三种 epsilon 配置，不合并成一个未经验证的新实验。
2. 记录人工驾驶车辆控制参数采样及随机状态。
3. 检查三种 epsilon 下的轨迹、参考速度、占用边界和求解时间。
4. 对照原 Notebook 的图件和数据文件，保留三组独立结果。
5. 不提前将 epsilon 解释为概率或碰撞风险上界；它首先是原算法中的占用阈值参数。

**CASE 3 验收：** 三组配置全部执行完成；制动和变道事件按预定仿真步触发；结果文件、动画和性能记录完整。

### 3.6 G0-5：CASE 4 — HighD 真实交通数据实验

**目标：** 复现原作者在 HighD 轨迹数据上的离线预测与虚拟自车规划流程。

已核实的实验结构：

- 输入车辆轨迹文件：\`ID452.npy\`、\`ID454.npy\`、\`ID455.npy\`、\`ID456.npy\`、\`ID457.npy\`、\`ID458.npy\`、\`ID459.npy\`。
- 7 辆真实交通车辆作为周围车辆。
- 虚拟自车索引为 7。
- 时间步长 0.32 s，预测步数 25，仿真帧数 28。
- Notebook 将流程分成 IAIMM-KF 预测和 MPC 规划两段。
- 观测数据通过多元高斯噪声扰动，涉及随机数生成。

运行要求：

1. 校验 7 个输入文件均存在、可读取，并记录 SHA。
2. 先独立跑通 6.1 IAIMM-KF 预测段，再跑 6.2 MPC 规划段。
3. 检查真实轨迹、加噪观测、预测轨迹和虚拟自车轨迹的时间对齐。
4. 记录噪声协方差、随机种子状态和预测耗时。
5. 不将 HighD 结果表述为半挂卡车实车验证；它仅用于原始方法的真实交通轨迹离线评估。

**CASE 4 验收：** 预测和规划两段均可执行；所有输入轨迹时间索引有效；输出与真实轨迹可对齐；随机噪声和性能记录完整。

### 3.7 G0-6：Policy-based / Sequence-based 补充实验

该实验位于独立 MATLAB 目录，需单独配置 MATLAB 与 CasADi。

建议在 Python CASE 1–4 通过后再处理。它用于理解 Policy-based 和 Sequence-based 优化的结构差异，不阻塞原始 Python 主实验复现，也不作为第一版卡车预测模块的交付条件。

---

## 4. 随机性、结果归档与复现标准

### 4.1 原样复现与固定随机种子分开

原代码存在随机采样路径：

- IAIMM-KF 的不确定性估计会从离线参数集合中抽样；
- CASE 3 的人工驾驶模型会随机采样控制参数；
- CASE 4 会对观测添加多元高斯噪声。

因此执行两种不同实验：

**Run A — Author-original run**

- 不插入新的随机种子设置；
- 不修改原始采样实现；
- 记录运行时随机状态（如果无法还原则明确标注）；
- 目标是确认原作者代码能否按原始流程运行。

**Run B — Controlled-seed diagnostic**

- 在隔离副本中固定 NumPy 随机种子；
- 不修改算法逻辑；
- 连续运行至少两次；
- 检查同一环境下的输出是否可重复；
- 该实验属于复现性诊断，不替代 Run A。

不要求随机实验的原始输出逐位一致。比较时应区分确定性输出、随机采样输出和求解器数值差异，并给出合理容差和统计区间。

### 4.2 每次运行的归档结构

建议每个实验采用独立 run_id，归档结构如下：

    reproduction/
      CASE_1/
        run_<run_id>/
          manifest.json
          environment.txt
          source_hashes.txt
          execution.log
          executed_notebook.ipynb
          solver_status.csv
          timing.csv
          outputs/
          figures/
          summary.md

CASE 2–4 采用相同结构。

manifest 至少记录：

- 仓库、分支、HEAD SHA；
- 原始代码基线 SHA；
- Notebook 与 Python 源文件 SHA；
- OS、CPU、Python、NumPy、SciPy、CasADi、IPOPT、scikit-image 版本；
- 线性求解器配置；
- 实验参数；
- 随机种子或随机状态是否可追溯；
- 开始/结束时间、总耗时；
- 输出文件路径和 SHA256；
- 运行是否通过，以及失败位置。

大型输出默认不提交仓库；仓库内保留可审查的摘要、manifest 和结果链接。

### 4.3 G0 总验收门禁

只有满足以下条件，才允许签署 G0 PASS：

- [ ] 环境与依赖版本冻结；
- [ ] IPOPT 和线性求解器配置确认；
- [ ] CASE 1 完整复现；
- [ ] CASE 2 完整复现；
- [ ] CASE 3 三种 epsilon 配置完整复现；
- [ ] CASE 4 预测与 MPC 两段完整复现；
- [ ] 运行日志、执行 Notebook、输出和哈希归档；
- [ ] 随机性与可复现性边界说明清楚；
- [ ] 仓库原始代码、输入和原始结果没有非预期修改；
- [ ] 所有失败均已解释，未通过跳帧或隐藏异常制造成功结果。

G0 可以分实验签收，但在 CASE 1 未通过前，不启动算法修复和重构。

---

## 5. G1 — 原始算法只读审查

**前置条件：G0 至少完成 CASE 1；完整算法优化前要求 CASE 1–4 全部有复现记录。**

本阶段只分析，不修改算法。审查问题必须有源码位置、数学依据或可复现实验反例。

### 5.1 IAIMM-KF / Bayesian Mode Estimation

重点检查：

1. 模式转移矩阵的行列方向、先验概率和归一化约定；
2. IMM mixing 概率和状态混合公式；
3. 状态协方差混合项是否包含模式间均值差；
4. Kalman innovation、innovation covariance 和 likelihood 计算；
5. 模式后验归一化、极小似然和数值下溢；
6. 未激活模式、零概率模式和 None 状态处理；
7. 行为代价伪观测对模式概率的影响；
8. 模式概率是否具有可校准的统计解释。

### 5.2 不确定性采样

重点检查：

1. 离线参数集合的维度、配对关系和样本含义；
2. 纵向与横向参数是否正确配对抽样；
3. 采样索引上界是否遗漏最后一个候选样本；
4. 采样数 K_sampling 对方差估计的影响；
5. 是否对不同模式采用一致的采样语义；
6. 预测方差是否随时间、状态和模式合理变化；
7. 随机数生成器是否可控、是否存在全局随机状态耦合。

特别注意：现有代码中出现 \`np.random.randint(0, len(K_set) - 1)\`。NumPy 的 high 参数不包含在抽样范围内，这会使最后一个索引无法被抽到。该项应作为 G1 明确核验的问题；G0 阶段不得直接修复。

### 5.3 GMM Occupancy

重点检查：

1. 每个模式的权重是否与 IMM 后验概率一致；
2. 协方差是否仅使用对角项，是否忽略位置相关性；
3. 单个 Gaussian PDF 归一化后再混合的概率语义；
4. epsilon 阈值与真实概率之间是否存在被误读的风险；
5. 多个分离等值线最终被压成一个轴对齐包围盒所造成的拓扑损失；
6. \`find_contours\` 没有轮廓时的异常处理；
7. 网格分辨率、坐标换算和车辆尺寸膨胀；
8. 预测时刻之间的占用连续性。

### 5.4 Priority Sort / ProjectSpeed / Interaction

重点检查：

- 处理顺序是否改变预测与安全速度结果；
- 已处理车辆是否完整进入后续车辆约束；
- 车道边界、车道中心和车道切换条件；
- ProjectSpeed/QCQP 的可行性与约束覆盖；
- 不同 Agent 数量和模式数量下的复杂度；
- 该机制应被准确称为优先级顺序耦合，而不是联合博弈均衡求解。

### 5.5 Moving-Target MPC / IPOPT

重点检查：

- 状态和控制离散化、RK4 实现与单位；
- 动力学约束和输入边界；
- 纵向时距约束与障碍物边界的对应关系；
- 松弛变量是否可能掩盖安全约束违反；
- IPOPT 返回状态、warm-start 和异常路径；
- 规划失败时是否存在旧解误用；
- 求解时间尾部和超时行为。

### 5.6 G1 交付物

- 原始实现审查报告；
- 问题清单（Issue ID、严重度、源码位置、数学依据、复现步骤）；
- 原始算法流程图；
- 数值稳定性和随机性报告；
- 修复优先级及影响范围。

G1 报告应区分“确定的实现错误”“设计限制”“数值风险”和“需要数据验证的假设”，不能把所有设计选择都定性为 bug。

---

## 6. G2 — 原始实现受控修复

**目标：** 修复 G1 中确认的问题，同时维持原始算法和修复版本之间的可追溯关系。

规则：

1. 一次只处理一个明确的问题；
2. 每项修复先添加最小反例或单元测试；
3. 修复后先跑相关单测，再跑 CASE 1；
4. 影响公共算法路径的修复必须回归 CASE 2–4；
5. 对输出变化给出原因解释，不能只报告“测试通过”；
6. 不允许把算法结构升级混入 bug fix；
7. 原始版本与修复版本的输出必须并列归档。

建议修复类别：

- 数组维度、索引边界和 None 状态处理；
- 随机采样上界、随机数生成器和可重复性；
- IMM 概率归一化与协方差数值稳定性；
- Occupancy 空轮廓、非有限值和边界情况；
- 优化器失败、超时和不可行状态处理。

G2 通过标准：每个 P0/P1 问题均有测试证据，CASE 1–4 回归完成，原始结果仍可恢复。

---

## 7. G3 — 算法模块化与数据契约

**目标：** 在原始算法已复现、关键问题已处理后，再把 Notebook 研究代码抽离为独立模块。

建议目标目录：

    isa_mpc/
      interfaces/
        agent_state.py
        prediction.py
        occupancy.py
        safety_constraints.py
      prediction/
        imm_filter.py
        mode_transition.py
        bayesian_fallback.py
        neural_adapter.py
      uncertainty/
        parameter_sampling.py
        covariance.py
        calibration.py
      occupancy/
        multimodal_occupancy.py
        polygon_occupancy.py
      interaction/
        priority_policy.py
        speed_projection.py
      optimization/
        original_isa_mpc.py
        solver_adapter.py
      truck/
        geometry.py
        articulated_model.py
        swept_envelope.py
      integration/
        minco_adapter.py
        otmpc_adapter.py
      tests/
      configs/

模块化约束：

- 算法模块不能依赖 Notebook 全局变量；
- 时间戳、坐标系、单位、状态维度必须显式；
- 参数由配置对象传入，禁止散落的隐式常量；
- 随机数由显式 RNG/seed 注入；
- 数值算法提供输入合法性检查和明确失败状态；
- 保留原始 CASE 输出的 regression fixture；
- 不在这一阶段改变算法数学定义。

### 7.1 统一输入契约

周围车辆状态至少包括：

- agent_id、agent_class；
- timestamp、frame_id；
- x、y、yaw；
- vx、vy、ax、ay、yaw_rate；
- length、width；
- lane_id 或 route_corridor_id；
- state_covariance 及其维度语义。

### 7.2 统一多模态预测契约

每个 Agent 的预测应包含：

- prediction_timestamp；
- time_grid；
- prediction_source（neural / bayesian_imm / fallback）；
- mode_id；
- mode_probability；
- trajectory；
- covariance；
- validity / confidence；
- 坐标系、单位和有效期。

如果 NN 只提供二维位置协方差，接口必须明确标识，不能假定它已经包含航向、速度和完整状态协方差。

### 7.3 统一安全约束输出契约

输出至少包括：

- 每个 Agent、每个 mode 的时序占用；
- mode probability 与 prediction source；
- 占用几何和不确定性膨胀；
- 自车牵引车、挂车和扫掠包络；
- 动态安全距离/速度上界/碰撞排斥约束；
- 输入时间戳、有效期、坐标系；
- fallback 状态和失败原因。

---

## 8. G4 — NN 主预测 + Bayesian IMM fallback

**目标：** 将原始 IAIMM-KF 的价值限定为独立、可解释的周围车辆预测模型，而不是让它替代已有 NN 主预测器。

目标策略：

| 条件 | 处理方式 |
|---|---|
| NN 预测有效且通过质量检查 | NN 作为主预测输入，IMM 提供独立对照和一致性监测 |
| NN 输出缺失、异常或 OOD | 使用 IMM 提供模型化 fallback |
| NN 与 IMM 明显不一致 | 触发分歧诊断；保留风险占用并集或采用保守约束，不直接平均轨迹 |
| NN 与 IMM 均不可用 | 使用受限可达包络和保守速度/停车策略 |
| 概率尚未校准 | 不把 mode probability 直接解释成碰撞概率或安全保证 |

第一版不训练新预测网络。只实现已有 NN 输出适配、IMM fallback、输入质量检查和分歧监测。

对照组：

1. Constant Velocity / Constant Acceleration；
2. 原始 IAIMM-KF；
3. 现有 Neural Predictor；
4. Neural Predictor + IMM fallback；
5. Neural Predictor + IMM disagreement monitor。

验收至少包含预测误差、概率校准、真实轨迹覆盖率、OOD/异常输入行为和 fallback 触发统计。

---

## 9. G5 — 多模态动态占用与交互安全约束

**目标：** 从原始 GMM Occupancy 的单个矩形输出，升级为保留 mode 结构和时间信息的动态占用集合。

开发要求：

1. 每个模式独立保存轨迹、概率和协方差；
2. 支持位置、航向以及必要的速度/状态不确定性；
3. 优先采用椭圆、有向多边形或可验证的占用集合；
4. 不把分离的多模态区域默认填成一个整体包围盒；
5. 预测误差、定位误差和模型误差的膨胀来源必须可追溯；
6. 多 Agent 联合模式组合采用受控筛选，避免笛卡尔积爆炸；
7. 只有在概率校准和统计假设成立后，才引入 chance constraint；
8. 未校准阶段采用明确语义的鲁棒占用或集合并集。

交付物：

- Multi-modal Occupancy Builder；
- 多模式占用可视化；
- 实际轨迹覆盖率统计；
- false-safe / false-alarm 分析；
- Agent 数量和 mode 数量增长时的复杂度报告。

---

## 10. G6 — 49 t 半挂卡车几何、动力学与动态包络

**目标：** 将预测与占用输出转换成适用于目标半挂卡车的动态安全约束。

目标车辆配置：

- 车辆总质量：约 49 t；
- 牵引车长度：约 7.5 m；
- 挂车长度：约 13 m；
- 总长：约 20.5 m；
- 单节铰接，不扩展为多节铰接列车；
- 目标速度：60–80 km/h；
- 重点场景：城市道路、路口转弯、连续弯道、高速切入和前车急刹。

### 10.1 几何建模

必须从真实车辆参数确认：

- 牵引车参考点、前后轴位置和车身轮廓；
- 牵引点相对牵引车参考点的偏移；
- 挂车牵引点到轴组的位置；
- 挂车轴组和车身轮廓；
- 牵引车与挂车之间的铰接角定义；
- 车辆外形、定位误差和模型误差余量。

7.5 m 和 13 m 只能作为车身长度初值，不能直接替代轴距、牵引点偏移和轴组位置。

### 10.2 动力学建模

单铰接车辆至少需要表示：

- 牵引车纵向/横向速度；
- 牵引车航向角和横摆角速度；
- 转向状态；
- 挂车航向；
- 铰接角及铰接角速度；
- 牵引车和挂车的几何参考点。

60–80 km/h 不能只依赖未经验证的低速运动学模型。正式动态可行性验证需要逐步纳入轮胎侧向力、横摆动力学、制动能力、附着约束和执行器动态。低速运动学模型可以用于几何单测和初始化，不得被当成高速动态模型的验收替代品。

### 10.3 动态包络

每个预测时刻分别生成牵引车和挂车有向多边形，并构造时间区间扫掠包络。

必须覆盖：

- 挂车内轮差；
- 挂车外摆；
- 转弯时牵引车/挂车扫掠区域；
- 路沿、隔离设施和相邻车辆碰撞；
- 铰接角、横摆角速度、横向加速度和制动边界；
- 定位、预测和车辆模型误差的保守余量。

交付物：Truck Geometry、单铰接车辆模型、Swept Envelope、几何回归测试和动力学验证报告。

---

## 11. G7 — 接入现有规划体系

本项目最终交付的是预测与交互安全约束层，不是替代现有规划器。

目标链路：

    Perception / Tracking
             |
             v
    Multi-agent State Adapter
             |
       +-----+------------------+
       |                        |
       v                        v
    Neural Predictor       Bayesian IMM
       |                        |
       +-----------+------------+
                   |
                   v
       Prediction Validation / OOD
                   |
                   v
       Multi-modal Occupancy Builder
                   |
                   v
       Truck Swept-envelope Collision
       and Interaction Constraint Layer
                   |
          +--------+--------+
          |                 |
          v                 v
      Dynamic MINCO       OT-MPC
      Main Planning     Safety Optimization
          |                 |
          +--------+--------+
                   |
                   v
          GaeaRT Safety Manager
                   |
               Execute / MRM

职责边界：

- NN：主预测；
- Bayesian IMM：独立预测 fallback 和一致性监测；
- Occupancy Builder：时序多模态占用；
- Truck Envelope：牵引车/挂车动态包络；
- Constraint Layer：输出规划器可消费的约束；
- Dynamic MINCO：主轨迹生成；
- OT-MPC：现有安全优化/轨迹修正路径；
- GaeaRT Safety Manager：最终安全门禁和 MRM 仲裁。

接入要求：

1. 明确预测、占用和规划轨迹的时间基准；
2. 明确坐标系、单位和有效期；
3. 预测更新失败时不能继续消费过期占用；
4. 求解不可行、超时或输入失效时提供确定性降级；
5. 保留最终 Safety Manager，不把预测模型当作安全证明；
6. 不把原 Moving-Target MPC 作为新的主规划器接入。

---

## 12. G8 — 场景验证、回归与性能验收

### 12.1 场景矩阵

| 场景 | 验证重点 |
|---|---|
| 高速 Cut-in | 多模态变道预测、占用覆盖、提前减速 |
| 前车急刹 | 预测失配、动态制动距离、fallback |
| 相邻车道并行 | 侧向占用、航向不确定性、换道冲突 |
| 城市路口转弯 | 挂车内轮差、外摆、路沿侵入 |
| 连续弯道 | 60–80 km/h 横向动力学、铰接角和扫掠包络 |
| 低附着路面 | 制动可行性、轮胎力约束和保守包络 |
| NN / IMM 分歧 | 分歧检出、占用并集、fallback 切换稳定性 |
| 输入缺失/时间戳过期 | 明确失效状态、禁止使用过期预测 |
| 优化器超时/不可行 | 确定性降级和 MRM 接口 |

### 12.2 数据来源

- HR 实车数据：用于真实车辆状态、场景回放和安全约束验证；
- nuPlan：用于道路交互场景和规划行为对照；
- HighD：用于原始 ISA-MPC 的交通预测基线，不代表半挂卡车实车能力；
- 自建卡车专项场景：覆盖 20.5 m 车身、挂车扫掠、切入、急刹和路口转弯。

### 12.3 验收指标

**预测质量**

- minADE / minFDE；
- NLL / Brier Score；
- 模式概率校准；
- 不同时域真实轨迹覆盖率；
- NN/IMM 分歧检出率；
- fallback 有效性和触发统计。

**占用与安全约束**

- 实际轨迹占用覆盖率；
- false-safe rate；
- false-alarm rate；
- 牵引车/挂车多边形碰撞检测一致性；
- 路沿侵入与外摆漏检；
- 最小安全距离和动态制动可行性。

**规划质量**

- 碰撞和约束违反次数；
- 最小间距；
- 轨迹可行率；
- 速度跟踪误差；
- 横向加速度、横摆角速度和铰接角边界违反；
- 任务进度和 MRM 触发合理性。

**实时性**

- 目标规划周期：10 Hz；
- 端到端 P95 目标：不超过 100 ms；
- 同时记录 P99 和 worst-case；
- 分别测量预测、占用构造、包络传播、约束生成和优化求解；
- 超过 deadline 时使用明确的降级路径，不得使用过期约束。

以上指标是开发验收目标，不代表当前原始算法已经达到。

---

## 13. 里程碑与阶段准入

| Gate | 里程碑 | 主要交付物 | 准入下一阶段条件 |
|---|---|---|---|
| G0 | 原始代码复现 | 环境锁定、CASE 1–4 复现报告、原始输出归档 | 四组实验均有可追溯运行结论；CASE 1 必须通过 |
| G1 | 只读算法审查 | 数学审查、问题清单、风险分级 | 每个发现有证据和明确分类 |
| G2 | 受控修复 | 单问题提交、测试和回归报告 | P0/P1 问题关闭，原始结果仍可对照 |
| G3 | 模块化与契约 | 独立模块、接口契约、回归测试 | 不依赖 Notebook 可单独运行 |
| G4 | NN + IMM 双通路 | NN Adapter、Bayesian fallback、分歧监测 | 输入异常和模型分歧有确定行为 |
| G5 | 多模态占用 | Occupancy Builder、覆盖率报告 | 多模式拓扑保留，风险语义明确 |
| G6 | 卡车动态包络 | 单铰接模型、双刚体几何、Swept Envelope | 内轮差、外摆和路沿测试通过 |
| G7 | 规划器集成 | MINCO/OT-MPC Adapter、降级接口 | 接口、时序和失败行为通过测试 |
| G8 | 系统验收 | HR/nuPlan/专项场景回归、性能报告 | 安全、有效性和实时性目标有证据 |

### 13.1 当前实际执行顺序

当前只启动 G0：

1. 建立隔离运行环境；
2. 保护原始数据和 Notebook 输出；
3. 先跑 CASE 1；
4. CASE 1 通过后依次跑 CASE 2、CASE 3、CASE 4；
5. 完成 G0 报告；
6. 通过评审后再进入 G1。

**当前不启动 G2–G8 的代码实现。** 后续阶段先保留在路线图中，避免多个研究方向并行展开导致基线失真。

---

## 14. 风险边界与必须坚持的技术判断

1. IMM 模式后验概率不是天然校准的碰撞概率，也不是安全保证。
2. 原始 GMM Occupancy 的 epsilon 不是 chance constraint 的风险概率。
3. 优先级排序与速度投影形成顺序交互耦合，不等于联合多智能体博弈求解。
4. 原始乘用车模型没有挂车状态，不能直接承担半挂卡车安全包络计算。
5. HighD 离线实验不能替代 HR 实车回放和卡车专项验证。
6. 平均求解时间不能证明实时性，必须记录 P95/P99/worst-case。
7. 预测覆盖率、碰撞漏检率和概率校准必须与 ADE/FDE 一起报告。
8. 安全约束层不能取代 GaeaRT Safety Manager 的最终门禁和 MRM。
9. 不允许用“更复杂的模型”掩盖数据、标定、时序和接口契约问题。
10. 原始代码的任何修改都必须保留修复前后差异和回归证据。

---

## 15. 本轮首批任务清单

当前开发分支的第一轮只执行以下事项：

- [ ] 检查本地/服务器 Git 工作区与远端分支一致；
- [ ] 建立 Python 3.10.12 隔离环境；
- [ ] 安装并记录依赖，不做无依据的版本升级；
- [ ] 验证 CasADi + IPOPT，记录 MA57 可用性；
- [ ] 复制 CASE 1 数据与 Notebook 到隔离运行目录；
- [ ] 原样执行 CASE 1；
- [ ] 保存 executed Notebook、日志、输出、性能和文件哈希；
- [ ] 核验 CASE 1 输出和数值状态；
- [ ] CASE 1 签收后再运行 CASE 2；
- [ ] 依次完成 CASE 3 和 CASE 4；
- [ ] 汇总 G0 原始复现报告；
- [ ] G0 评审通过后，才建立 G1 只读审查任务。

---

## 16. 关键文件索引

- [原始论文与依赖说明](README.md)
- [上位卡车适配分析与架构方案](TRUCK_ADAPTATION_AND_DEVELOPMENT_PLAN.md)
- [CASE 1 主实验](Implementation/CASE_1_ISAMPC_SIM/main.ipynb)
- [CASE 1 IMM/KF](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py)
- [CASE 1 ISA-MPC](Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py)
- [CASE 2 SC-MPC](Implementation/CASE_2_SCMPC_SIM/SC_MPC.py)
- [CASE 3 人工驾驶模型](Implementation/CASE_3_ISAMPC_SIM/Driver_Model.py)
- [CASE 4 HighD 实验](Implementation/CASE_4_ISAMPC_HDDATA_SIM/main.ipynb)
- [Policy-based / Sequence-based 补充实验](policy-vs-sequence-optimization)

---

## 17. 最终执行结论

本仓库的后续价值不在于把原始 ISA-MPC 原封不动地移植为半挂卡车规划器，而在于提取其中可复用的 Bayesian 多模态行为估计、预测不确定性和交互安全约束思想。

但这些改造必须建立在原始实现已被实际运行和理解的基础上。

因此，**本轮唯一的首要交付是原始 CASE 1–4 的可信复现基线。** 在此之前，不改算法、不做重构、不提前引入新预测器，也不替换求解器。只有先确认原始实现的真实行为、数值问题和计算成本，后续每一项优化才有可靠的对照依据。
