# ISA-MPC 仓库分析与半挂卡车适配开发计划

> 文档类型：技术分析与研发路线（Research-to-Engineering Plan）  
> 目标仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 上游仓库：`JianZhou1212/interaction-safety-aware-motion-planning`  
> 分析基线：`main @ 3c72e0248cc16d40960692e456d3d5a30eeeb977`  
> 目标车辆：49 t 牵引半挂卡车，牵引车约 7.5 m、挂车约 13 m，单节铰接，目标运行速度 60–80 km/h  
> 目标定位：将原方法改造成卡车规划系统中的 **Bayesian Multi-agent Prediction Fallback + Interaction-aware Safety Constraint Generator**，而不是直接移植为完整车端规划器。

---

## 1. 执行摘要与结论

### 1.1 项目是什么

本仓库实现了论文：

**Interaction-Aware Motion Planning for Autonomous Vehicles with Multi-Modal Obstacle Uncertainty Predictions**

Jian Zhou、Björn Olofsson、Erik Frisk，IEEE Transactions on Intelligent Vehicles，2023，DOI：[10.1109/TIV.2023.3314709](https://doi.org/10.1109/TIV.2023.3314709)。

其核心不是单纯的 MPC，而是一条由周围车辆多模态行为估计、预测不确定性建模、交互式安全速度调整、障碍物占用区域构造和自车 Moving-Target MPC 组成的规划链路。

### 1.2 对本项目的价值判断

| 子模块 | 研究价值 | 卡车项目中的建议 |
|---|---|---|
| IAIMM-KF | IMM 多模型贝叶斯状态估计与行为模式概率更新 | **重点保留并重构**，作为 NN 预测的独立 fallback / consistency monitor |
| 多模态轨迹预测 | 对不同车道保持、左变道、右变道模式分别预测 | **保留模式化预测思想**，扩展到神经网络输出接口 |
| 参数采样不确定性 | 对模型参数采样并估计预测方差 | 保留为 baseline；增加数据驱动校准 |
| GMM Occupancy | 将多模式预测与方差转换成障碍物占用区域 | **重点重构**，保留多模态拓扑与时序信息 |
| ProjectSpeed / 安全速度投影 | 根据其他车辆占用约束修正各模式参考速度 | 借鉴约束生成思想，不直接沿用固定车道实现 |
| Moving Target MPC | 以目标车道、目标速度为终端目标进行滚动优化 | 仅作为算法参考，不作为卡车主规划器 |
| 乘用车运动学模型 | 单车身、单刚体、运动学自行车近似 | **必须替换**，不能靠修改车辆长度完成迁移 |

**推荐结论：**

1. 将 `IAIMM_KF` 作为可解释的贝叶斯多模态预测基线，服务于周围车辆，而不是将它误认为能够保证安全的预测器。
2. 将 `SafetyAwareOccupancy` / `GMM_Model` 的思路重构为时序动态占用集合，支持 NN 与 Bayesian fallback 两种预测来源。
3. 将交互预测结果转换成卡车可消费的速度上界、动态障碍物包络和时空避碰约束。
4. 保留现有 **Dynamic MINCO + OT-MPC + GaeaRT Safety Manager** 规划体系，不再引入一套并行的乘用车 ISA-MPC 作为主规划器。

---

## 2. 仓库基线与代码组织

### 2.1 Fork 基线

当前 fork 的 `main` 与上游 `main` 指向同一个基线提交：

- Commit：`3c72e0248cc16d40960692e456d3d5a30eeeb977`
- Commit message：`update`
- 上游最后一次代码提交时间：2023-10-17
- 当前 fork 在本次分析前没有额外的算法实现差异。

因此，后续改造应将该提交作为原始研究实现的冻结基线，所有卡车适配在独立分支上完成，不直接覆盖原始实验代码。

### 2.2 目录结构

| 路径 | 内容 | 作用 |
|---|---|---|
| `Implementation/CASE_1_ISAMPC_SIM` | IAIMM-KF、ISA-MPC、CAM 与仿真 Notebook | 基础 ISA-MPC 多车仿真实验 |
| `Implementation/CASE_2_SCMPC_SIM` | IAIMM-KF、SC-MPC 与仿真 Notebook | 与 Scenario MPC 的对照实验 |
| `Implementation/CASE_3_ISAMPC_SIM` | ISA-MPC、Driver_Model、CAM 与 Notebook | 引入人工驾驶车辆和不同安全参数的实验 |
| `Implementation/CASE_4_ISAMPC_HDDATA_SIM` | IAIMM-KF、ISA-MPC 与 HighD 数据 | 基于 HighD 交通轨迹的离线回放/仿真 |
| `policy-vs-sequence-optimization` | MATLAB 代码、结果文件和图件 | Policy-based 与 Sequence-based Optimization 对照 |
| `README.md` | 论文信息、依赖提示、补充实验说明 | 项目入口 |

主要技术栈为 Python、NumPy、SciPy、scikit-image、CasADi、IPOPT，以及对照实验中的 MATLAB / CasADi。参数通过 `Model_Parameters.mat` 保存，场景数据使用 `.npy`、`.mat` 和 Notebook。

### 2.3 仓库工程成熟度

当前仓库属于论文配套研究代码，不是可直接部署的规划软件包：

- 核心实验入口主要是 Jupyter Notebook，算法模块与实验流程耦合较多。
- 存在多份 `.ipynb_checkpoints`、`__pycache__` 和已跟踪的 `.pyc` 文件。
- 未发现统一的 `requirements.txt` / `pyproject.toml`、自动化测试目录或 CI 工作流。
- 未发现根目录 LICENSE 文件，**不能默认该代码可以直接用于商业产品或任意再分发**。在产品化复用前，需要先确认上游代码许可与论文相关资产的使用边界。
- 结果图、视频和数据文件与算法源码混放，缺少明确的数据版本、实验配置和机器可复现说明。

建议将原仓库保留为算法参考和 baseline，卡车实现逐步迁移到独立、可测试的模块结构。

---

## 3. 原算法的实际工作机制

## 3.1 周围车辆状态与七种行为模式

原实现将每个周围车辆的状态表示为六维向量：

```text
[x, vx, ax, y, vy, ay]
```

其中包含纵向位置、速度、加速度，以及横向位置、速度、加速度。观测矩阵主要选取 `x`、`vx`、`y`。

每辆车使用七个离散子模型，对应三车道道路上的行为模式：

| Mode | 当前/目标车道含义 | 解释 |
|---|---|---|
| m0 | Lane 1 → Lane 1 | 第一车道保持 |
| m1 | Lane 1 → Lane 2 | 从第一车道向第二车道变道 |
| m2 | Lane 2 → Lane 1 | 从第二车道向第一车道变道 |
| m3 | Lane 2 → Lane 2 | 第二车道保持 |
| m4 | Lane 2 → Lane 3 | 从第二车道向第三车道变道 |
| m5 | Lane 3 → Lane 2 | 从第三车道向第二车道变道 |
| m6 | Lane 3 → Lane 3 | 第三车道保持 |

每个子模型使用离线识别的纵向、横向控制器参数，构造相应的线性离散状态转移模型。

这是一种有限模式的驾驶行为表示，不是任意道路拓扑下通用的行为词典。其七模式定义与三车道假设紧密绑定。

参考代码：

- [IAIMM_KF.py — 模型初始化与状态定义](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L9-L35)
- [IAIMM_KF.py — 模式条件下的状态预测与 Kalman Filter](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L107-L190)
- [Initialization_SV.py — 各车道初始模式分布](Implementation/CASE_1_ISAMPC_SIM/Initialization_SV.py#L1-L190)

## 3.2 贝叶斯推断：IAIMM-KF

仓库确实实现了贝叶斯模式概率更新，核心是 **Interacting Multiple Model Kalman Filter（IMM-KF）**，而不是贝叶斯神经网络。

其更新过程可以概括为：

1. 根据上一时刻模式概率 `mu_k_1` 和模式转移矩阵 `Pr`，计算当前模式的先验概率。
2. 按 IMM mixing 规则融合各模式的状态估计和协方差。
3. 对每个有效模式运行 Kalman Filter，得到状态后验、创新残差和创新协方差。
4. 计算模式似然并更新模式后验概率。
5. 根据后验模式概率融合状态，同时保留各模式轨迹供后续占用区域计算。

模式转移矩阵由 `ProTrans()` 根据车辆前后时刻所在车道手工定义。也就是说，模式转移具有明确的贝叶斯先验，但转移结构和概率不是在线学习得到的。

原代码还有一个值得注意的设计：`Final_Return()` 将模式对应的加速度代价、横向代价、速度误差和车道位置误差构造为 `ActPse`，再把 `sqrt(ActPse)` 拼接到观测创新中，形成扩展似然。该项会影响最终模式后验，因此原实现的模式选择并非纯粹依赖传感器观测残差，而是融合了人为设计的行为代价。

**准确定位：** 它是带有人工模式转移先验和行为代价伪观测的 IMM 贝叶斯状态/模式估计器。它可以为周围车辆提供可解释的模式概率与状态预测，但不等价于完整的多智能体博弈推断，也不提供形式化安全保证。

参考代码：

- [IAIMM_KF.py — Fusion_Prim_Speed / KalmanFilter](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L35-L190)
- [IAIMM_KF.py — Final_Return 中的模式似然与后验概率](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L247-L348)
- [IAIMM_KF.py — 手工模式转移矩阵 ProTrans](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L538-L581)

## 3.3 交互建模：不是联合 Game Solver

原方法的交互性主要通过 **Priority Sort + ProjectSpeed** 实现：

- 根据车辆所在车道、当前位置和预测终点位置计算处理优先级。
- 按优先级依次处理车辆。
- 当前车辆预测时，将已经处理的车辆轨迹作为障碍物输入。
- 对每个行为模式求解安全参考速度，使预测轨迹尽可能满足与前序车辆的安全距离约束。
- 由调整后的参考速度重新生成当前车辆的模式轨迹。

因此，车辆之间存在通过障碍物约束和速度投影形成的交互耦合，但它不是同时求解所有 Agent 的联合博弈均衡，也不是对所有车辆联合意图分布进行贝叶斯推断。

这种顺序处理方式有两个重要影响：

1. **结果可能依赖处理顺序。** 优先级排序和已处理车辆集合会影响后续车辆的参考速度。
2. **交互表达能力有限。** 它主要体现为纵向避碰和车道占用约束，不包含完整的对手响应策略、协商或反事实博弈。

对卡车项目而言，可以借鉴这种“预测结果影响安全约束”的思想，但不应把它包装成完整的多 Agent Game Planning。

参考代码：

- [IAIMM_KF.py — ProjectSpeed](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L192-L246)
- [main.ipynb — Priority Sort 与多车顺序更新流程](Implementation/CASE_1_ISAMPC_SIM/main.ipynb)

## 3.4 预测不确定性与 GMM Occupancy

原方法通过离线识别的控制器参数集合进行采样，分别估计每个行为模式下纵向、横向预测轨迹的方差。随后使用模式概率作为混合权重，构造二维高斯混合占用密度。

`GMM_Model()` 的实际处理过程为：

1. 收集各有效模式在当前预测时刻的均值和方差。
2. 使用对角协方差矩阵构造二维 Gaussian：
   `diag(var_x, var_y)`。
3. 将各模式 Gaussian 加权叠加，得到混合密度。
4. 以 `epsilon * max(density)` 为阈值提取等值线。
5. 对提取出的所有等值线求整体 min/max，转换成一个轴对齐矩形。
6. 根据车辆长宽和膨胀系数增加几何余量。

这里有一个重要的工程事实：**原代码最终不是把多个 Gaussian 的独立占用区域原样交给规划器，而是把所有等值线包进一个轴对齐矩形。** 如果多个模式形成相互分离的占用区域，这种处理会填补模式之间的空隙，损失多模态拓扑信息，并可能过度保守。

此外，当前密度构造中每个 Gaussian PDF 会先除以自己的最大值，再参与混合。因此该密度主要用于构造相对阈值轮廓，不应直接解释为经过校准的联合碰撞概率。

`epsilon` 是相对密度阈值，不是已经校准的 chance-constraint 风险概率。不能将 `epsilon=0.8` 或 `epsilon=0.1` 直接当成可证明的安全概率。

参考代码：

- [IAIMM_KF.py — EstimateUncertainty](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py#L349-L537)
- [ISA_MPC.py — SafetyAwareOccupancy 与 GMM_Model](Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py#L108-L245)

## 3.5 原 ISA-MPC 规划器

原自车模型采用八维状态：

```text
[x, y, phi, v, a, j, delta, omega]
```

其中控制输入为 `snap` 和 `alpha`，分别作用于纵向 jerk 和转向角速度的变化。模型通过 RK4 离散化，并由 CasADi Opti 构造优化问题，使用 IPOPT 求解。

其规划过程为：

1. 生成三个候选目标车道。
2. 根据周围车辆占用区域，计算各目标车道的安全参考速度。
3. 计算各候选模式的纵向加速度、横向加速度、速度误差和车道误差代价。
4. 选择代价最小的候选模式。
5. 将目标车道、目标速度和最近障碍物纵向边界送入 Moving Target MPC。
6. 输出滚动时域轨迹和控制量。

MPC 中包含速度非负、纵向加速度和转向角边界，以及带松弛变量的纵向时距约束。其安全约束本质上仍是根据目标车道和障碍物纵向边界构造的简化距离约束，并没有直接优化完整的二维多刚体碰撞几何。

参考代码：

- [ISA_MPC.py — 候选模式与 ProjectSpeed](Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py#L292-L351)
- [ISA_MPC.py — Final_Return 与 Moving Target MPC 调用](Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py#L353-L438)
- [ISA_MPC.py — 安全速度 QP 与 MT-MPC 动力学约束](Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py#L439-L552)

## 3.6 四组实验分别验证什么

| 实验 | 内容 | 对本项目的参考意义 |
|---|---|---|
| CASE 1 | 三车道多车仿真，包含多种行为模式和一辆制动车辆 | 理解完整 IAIMM-KF → Occupancy → ISA-MPC 流程 |
| CASE 2 | Scenario MPC，通过抽样生成场景占用，与 ISA 思路对照 | 参考多模态场景采样，但需要重新控制组合数量 |
| CASE 3 | 增加人工驾驶车辆模型，比较不同 `epsilon` 下的规划表现 | 参考行为响应与风险阈值敏感性分析 |
| CASE 4 | 使用 HighD 轨迹数据，加入观测噪声并进行离线预测实验 | 可作为真实交通轨迹上的预测 baseline，不等于卡车实车闭环验证 |

README 中的 Policy-based 与 Sequence-based 对照实验还表明：Policy-based 方法在部分概率设置下可以更不保守，但计算时间随模式和障碍物数量增长。这个结论对卡车场景中的多 Agent、多模态组合尤其重要。

---

## 4. 面向半挂卡车迁移时必须解决的问题

## 4.1 固定车道模式不适用于完整 L4 道路拓扑

原方法将道路简化为三条平行车道，使用固定的车道边界和七个模式。它不能直接表达：

- 城市路口转向、汇入、分流和无保护转弯；
- 非规则道路、弯道和匝道；
- 多车道拓扑变化以及临时车道；
- 车辆类别、道路优先权和交通规则对行为模式的影响。

改造时应将行为模式与道路拓扑解耦。建议先保留 Lane Keep / Lane Change Left / Lane Change Right 作为基础模式，再通过 lane graph、route corridor 和道路语义扩展模式集合。

## 4.2 不确定性表达不够完整

原实现主要估计纵向、横向的边缘方差，缺少：

- 纵横向交叉协方差；
- 速度、加速度与位置之间的时序相关性；
- 航向角及车辆朝向不确定性；
- 多模态之间的联合时序结构；
- 预测置信度校准和 OOD 识别；
- 基于真实误差统计得到的覆盖率保证。

尤其不能把二维轴对齐矩形直接作为高速半挂卡车的碰撞几何。

## 4.3 原安全约束不是完整碰撞约束

原实现先利用横向车道关系筛选可能发生冲突的障碍物，再以障碍物的纵向边界构造时距约束。它没有显式计算牵引车、挂车与周围车辆之间的完整多边形相交。

卡车至少需要考虑：

- 牵引车车身与障碍物的碰撞；
- 挂车内轮差导致的路沿侵入；
- 挂车外摆与相邻车道车辆的冲突；
- 铰接角变化引起的挂车扫掠区域；
- 预测不确定性、定位误差和车辆尺寸误差的联合膨胀。

## 4.4 乘用车模型不能通过改长度迁移

原实验参数使用约 4.3 m 长、1.8 m 宽的乘用车，前后轴参数约为 1.446 m 和 1.477 m。其自车模型是单车身运动学模型，不包含挂车自由度、铰接点运动和重型车辆横摆动力学。

本项目目标车辆为：

- 49 t 牵引半挂卡车；
- 牵引车约 7.5 m；
- 挂车约 13 m；
- 总长约 20.5 m；
- 单节铰接；
- 目标速度 60–80 km/h。

因此，不能仅把 `l_veh=4.3` 替换成 `20.5`。长度替换不会自动引入挂车姿态、内轮差、外摆、轮胎侧向力和制动能力。

## 4.5 求解器与实时性不能直接继承

原实现依赖 CasADi Opti + IPOPT，部分问题要求 MA57。README 中给出的计算时间来自特定实验和特定硬件/参数，不构成车端实时性证明。

原实验使用 `Ts=0.32 s`、`N=25`，对应约 8 s 的预测时域。它与当前规划链路的 10 Hz 周期并不相同。迁移后必须独立测量预测、占用构造、约束生成和优化求解的 P95/P99 延迟。

---

## 5. 推荐的卡车目标架构

### 5.1 总体定位

将本仓库的核心能力抽取为独立的交互安全约束生成模块：

```text
Perception / Tracking
        |
        v
Multi-agent State Adapter
        |
        +-----------------------------+
        |                             |
        v                             v
Neural Multi-modal Predictor    Bayesian IMM Fallback
        |                             |
        +-------------+---------------+
                      |
                      v
          Prediction Validation /
          Calibration / OOD Monitor
                      |
                      v
          Multi-modal Occupancy Builder
                      |
                      v
       Interaction-aware Safety Constraint
                   Generator
                      |
             +--------+--------+
             |                 |
             v                 v
       Dynamic MINCO         OT-MPC
       Main Planning       Safety Optimization
             |                 |
             +--------+--------+
                      |
                      v
            GaeaRT Safety Manager
                      |
                Execute / MRM
```

职责边界：

- **Neural Predictor**：提供主预测结果及多模态概率。
- **Bayesian IMM**：提供可解释的独立预测基线、低置信度 fallback 和预测一致性检查。
- **Occupancy Builder**：把预测轨迹及不确定性转换为时序占用集合。
- **Safety Constraint Generator**：结合卡车未来包络、道路 Corridor 和障碍物占用，生成规划器可消费的约束。
- **Dynamic MINCO**：负责主轨迹生成和连续性/动力学可行性。
- **OT-MPC**：负责既有规划链路中的安全优化和轨迹修正。
- **GaeaRT Safety Manager**：保留最终安全门禁和 MRM 职责。

不建议把 ISA-MPC 再作为一套独立完整规划器与 OT-MPC 并行运行。

### 5.2 NN 与 Bayesian fallback 的使用策略

建议采用“主预测 + 独立模型兜底 + 不一致性监控”，而不是直接把两个预测器的概率做无条件平均。

| 条件 | 推荐处理 |
|---|---|
| NN 输出有效、置信度和校准满足要求 | 使用 NN 多模态预测作为主输入，IMM 保留为一致性检查 |
| NN 输出缺失、异常或 OOD | 使用 Bayesian IMM 生成可解释的模式预测 |
| NN 与 IMM 明显不一致 | 保留两者的风险占用并集，或触发保守风险策略；不直接平均轨迹 |
| 两者均不可用 | 使用受限的运动学可达包络和保守速度/停车策略 |
| 预测概率未校准 | 不将概率直接解释为碰撞风险保证，采用鲁棒占用约束 |

IMM 本身也存在模型失配风险，所以它只能是独立 fallback，不能被称为安全证明或绝对安全兜底。最终安全性仍由经过验证的包络约束、规划器和 Safety Manager 共同保障。

### 5.3 建议的输入数据契约

建议在新模块中定义稳定、与原始 Notebook 解耦的接口。

**周围车辆输入：**

```text
AgentState:
  timestamp
  agent_id
  agent_class
  frame_id
  x, y, yaw
  vx, vy
  ax, ay
  yaw_rate
  length, width
  lane_id / route_corridor_id
  state_covariance
```

**多模态预测输入：**

```text
MultiModalPrediction:
  agent_id
  prediction_timestamp
  time_grid
  source                  # neural / bayesian_imm / fallback
  modes:
    - mode_id
      probability
      trajectory[T, state]
      covariance[T, state_dim, state_dim]
      validity
```

注意：如果上游 NN 只能提供二维位置协方差，则接口应明确标记其维度和语义，不得假设已经具备航向、速度和完整状态协方差。

### 5.4 建议的安全约束输出

```text
InteractionSafetyConstraints:
  timestamp
  time_grid
  obstacle_occupancies:
    - agent_id
      mode_id
      probability
      occupancy_polygon[T]
      uncertainty_margin[T]
      source
  truck_occupancy:
    tractor_polygon[T]
    trailer_polygon[T]
    swept_envelope[T]
  constraints:
    - pairwise_collision_exclusion
    - corridor_boundary
    - dynamic_speed_upper_bound
    - braking_feasibility
    - articulation_limit
  validity
  fallback_status
```

约束输出应携带时间戳、坐标系、有效期、预测来源和风险语义，避免规划器使用过期或语义不明的占用数据。

---

## 6. 半挂卡车模型与动态包络适配

## 6.1 车辆几何

建议将牵引车和挂车作为两个独立刚体处理：

[
mathcal F_{mathrm{truck}}(t)
=
mathcal F_{mathrm{tractor}}(t)
cup
mathcal F_{mathrm{trailer}}(t)
]

需要明确：

- 牵引车参考点、前后轴位置和车身矩形；
- 牵引点相对牵引车参考点的偏移；
- 挂车牵引点到挂车轴组的距离；
- 挂车轴组和车身外形；
- 转向、定位和车身尺寸的误差余量。

7.5 m + 13 m 是车身长度级别的初始输入，工程实现前还必须用真实车辆参数确认参考点、牵引点和轴组位置，不能直接把总长均分到车辆模型中。

## 6.2 动力学状态

建议至少维护以下状态：

[
X_{mathrm{truck}}=
[x,y,psi_T,v_x,v_y,r,delta,eta,dot{eta}]^T
]

其中：

- (psi_T)：牵引车航向角；
- (r)：牵引车横摆角速度；
- (delta)：转向状态；
- (eta)：牵引车与挂车铰接角；
- (dot{eta})：铰接角速度。

挂车航向可由牵引车航向和铰接角得到，挂车参考点的位置由牵引点和挂车几何关系传播。

60–80 km/h 的城市道路、路口和连续弯道场景，不应只依赖低速运动学铰接模型。应逐步加入：

- 牵引车前后轴轮胎侧向力；
- 牵引车横摆动力学；
- 挂车横摆/铰接动力学；
- 轮胎附着和侧向力饱和；
- 制动与转向执行器动态；
- 满载/载荷变化对质量、质心和惯量的影响。

安全包络模块可以先以经验证的几何传播接口落地，再逐步升级动力学精度；但在 60–80 km/h 的正式验收中，不能把未经验证的低速运动学模型当成完整动态模型。

## 6.3 动态安全包络

每个预测时刻分别计算牵引车和挂车的有向多边形，再构造扫掠区域：

[
mathcal S_{mathrm{truck}}[t_k,t_{k+1}]
=
operatorname{Sweep}
left(
mathcal F_{mathrm{tractor}},
mathcal F_{mathrm{trailer}}
ight)
]

随后将定位误差、预测误差和模型误差按明确的风险语义膨胀到包络中，与障碍物占用集合进行时空碰撞检查。

需要特别验证：

- 挂车内轮差；
- 挂车外摆；
- 牵引车与挂车在转弯过程中的扫掠区域；
- 挂车与路沿、隔离设施及相邻车辆的交叠；
- 铰接角、横摆角速度和横向加速度边界。

原仓库的 `GMM_Model()` 可以作为不确定性占用构造的研究起点，但其轴对齐矩形不能直接替代上述动态多刚体包络。

---

## 7. 分阶段开发路线

### Phase 0 — 原始实现冻结与可复现性审查（P0）

**目标：** 建立可信的原始算法 baseline，不在未复现实验前直接重写。

任务：

1. 冻结原始基线 Commit `3c72e024`。
2. 整理 Python、MATLAB、CasADi、IPOPT、scikit-image 版本和 MA57 可用性。
3. 分别运行 CASE 1–4，记录每个实验的配置、随机种子、输出图件和运行时间。
4. 核对 IMM 模式概率归一性、协方差半正定性和预测时序。
5. 检查 `epsilon` 对占用面积、误报和漏报的影响。
6. 对原始实现做只读代码审查，形成独立问题清单。

特别检查：`EstimateUncertainty()` 中多处使用 `np.random.randint(0, len(K_set)-1)`。由于 NumPy 的上界不包含在采样范围内，这种写法会排除最后一个候选样本；应确认是否为非预期行为，并在新实现中修正和固定随机数生成器。

**交付物：** baseline 复现报告、参数清单、性能基线、代码问题清单。

### Phase 1 — 算法模块化与接口解耦（P0/P1）

**目标：** 将 Notebook 研究代码整理为可单测、可集成的 Python 模块。

建议目录：

```text
truck_isa/
  interfaces/
    agent_state.py
    prediction.py
    safety_constraints.py
  prediction/
    imm_filter.py
    mode_transition.py
    bayesian_fallback.py
    neural_adapter.py
  uncertainty/
    covariance.py
    calibration.py
    risk_envelope.py
  occupancy/
    multimodal_occupancy.py
    polygon_occupancy.py
  interaction/
    priority_free_constraints.py
    speed_projection.py
  truck/
    geometry.py
    articulated_kinematics.py
    dynamic_model.py
    swept_envelope.py
  integration/
    minco_adapter.py
    otmpc_adapter.py
  tests/
```

任务：

- 将 IMM 状态更新、模式更新、预测传播和占用构造拆开。
- 将固定三车道常量替换为道路拓扑输入。
- 统一坐标系、时间戳、单位和状态维度。
- 使用配置文件替代 Notebook 中散落的硬编码参数。
- 为随机采样提供显式 seed 和可复现 RNG。
- 保留原始算法输出作为 regression baseline。

**交付物：** 独立模块、输入输出契约、单元测试、原始结果回归测试。

### Phase 2 — NN + Bayesian IMM 双通路预测（P1）

**目标：** 将原 IAIMM-KF 改造成周围车辆预测的独立 Bayesian fallback。

任务：

1. 保留七模式 IMM 作为高速公路/多车道基础场景 baseline。
2. 将模式转移矩阵参数化，改为根据 lane graph、道路拓扑和历史运动状态配置。
3. 设计 NN 预测结果适配器，将网络的 mode probability、trajectory 和 covariance 转换为统一预测契约。
4. 增加预测有效性检查、OOD 监测和概率校准。
5. 增加 NN 与 IMM 的分歧检测。
6. 明确 fallback 切换和保守占用策略，避免对两个预测器输出进行无依据的概率平均。

建议对照组：

- Constant Velocity / Constant Acceleration；
- 原始 IAIMM-KF；
- Neural Predictor；
- Neural Predictor + Bayesian IMM fallback；
- Neural Predictor + IMM disagreement monitor。

**交付物：** 多模态预测适配器、Bayesian fallback、校准报告和分歧诊断报告。

### Phase 3 — 多模态动态占用与风险约束生成（P1）

**目标：** 将原来的单矩形 GMM Occupancy 改为保留多模态结构的时序占用集合。

任务：

- 保留每个 mode 的独立轨迹、概率和协方差。
- 支持二维位置、航向及必要的状态协方差。
- 使用椭圆、凸多边形或其他可验证的占用表示。
- 保留互相分离的多模态占用，不再默认将所有模式压成一个整体轴对齐矩形。
- 对预测误差和定位误差进行校准。
- 在概率经过校准时研究 chance constraints；未校准时采用保守占用并集或鲁棒约束。
- 对多个 Agent 的联合模式组合采用 K-best / 风险筛选等受控方法，避免模式笛卡尔积爆炸。

**交付物：** Multi-modal Occupancy Builder、风险语义定义、碰撞覆盖率测试。

### Phase 4 — 半挂卡车几何、动力学与包络（P0/P1）

**目标：** 建立与真实 49 t 半挂车匹配的动态安全包络。

任务：

1. 录入真实牵引车、牵引点、挂车和轴组几何。
2. 实现牵引车/挂车双刚体位姿传播。
3. 建立铰接角和铰接角速度状态。
4. 实现牵引车与挂车的有向多边形碰撞几何。
5. 构造时序扫掠包络。
6. 对高速动态场景增加轮胎侧向力、横摆动力学、制动能力和附着约束。
7. 将路沿、道路边界和周围车辆统一转为时空占用约束。

**交付物：** Truck Geometry、Articulated Vehicle Model、Swept Envelope、几何与动力学验证报告。

### Phase 5 — 接入 Dynamic MINCO / OT-MPC（P1）

**目标：** 将交互安全约束接入现有规划体系，不重复建设完整 ISA-MPC。

任务：

- 将动态占用转换为 OT-MPC 可消费的约束或风险代价。
- 将卡车扫掠包络与 Dynamic MINCO 的轨迹时序对齐。
- 支持障碍物模式变化时的约束更新。
- 对不可行、求解超时、预测失效和约束冲突定义确定性降级路径。
- 保留 GaeaRT Safety Manager 作为最终执行门禁和 MRM 仲裁。
- 将原 Moving Target 的目标速度调整思想作为可选上游目标生成，不让其取代主轨迹优化。

**交付物：** MINCO / OT-MPC Adapter、端到端规划接口和故障降级测试。

### Phase 6 — 场景验证与实时性能验收（P0/P1）

**目标：** 证明预测、占用和规划约束在卡车场景中有效，并满足目标周期。

优先场景：

| 场景 | 重点验证 |
|---|---|
| 高速 Cut-in | 多模态变道预测、提前减速和动态安全距离 |
| 前车急刹 | 预测失配、制动可行性和风险 fallback |
| 相邻车道并行 | 侧向占用、航向不确定性和换道冲突 |
| 路口转弯 | 挂车内轮差、外摆和路沿碰撞 |
| 连续弯道 | 60–80 km/h 动态可行性、横向加速度和铰接角 |
| 低附着路面 | 制动距离、轮胎力饱和和保守包络 |
| NN / IMM 分歧 | 风险占用并集、fallback 切换和规划稳定性 |

数据与验证平台建议：

- HR 实车数据：用于真实车辆状态、场景回放和安全约束验证。
- nuPlan：用于道路交互场景与规划行为对照。
- HighD：保留为原始算法的交通预测 baseline，不将其作为半挂卡车实车能力证明。
- 自建卡车场景：重点覆盖长车身、挂车扫掠、切入和路口转弯。

**实时性目标：** 以 10 Hz 规划周期为目标，端到端 P95 延迟不超过 100 ms，并单独记录 P99 和最坏情况。预测、占用、约束生成和优化求解必须分别计时。若超过 deadline，应走确定性安全降级，而不是继续使用过期约束。

**交付物：** 场景测试集、回归报告、预测校准报告、碰撞覆盖率报告和实时性报告。

---

## 8. 验收指标

### 8.1 预测质量

- minADE / minFDE；
- Negative Log-Likelihood；
- Brier Score；
- 模式概率校准误差；
- 不同预测时域的置信区间覆盖率；
- 实际未来轨迹落入预测占用集合的覆盖率；
- NN / IMM 分歧检出率。

不能只用 minADE/minFDE 评价安全 fallback。还必须验证真实轨迹是否被预测占用覆盖。

### 8.2 安全约束质量

- 实际碰撞轨迹漏检率（false-safe rate）；
- 占用集合对实际轨迹的覆盖率；
- 牵引车/挂车多边形碰撞检测一致性；
- 路沿侵入和挂车外摆漏检率；
- 最小安全距离；
- TTC / 动态制动可行性；
- 不同风险等级下的误报率和漏报率。

### 8.3 规划质量

- 约束违反次数；
- 碰撞率和最小间距；
- 轨迹可行率；
- 速度跟踪误差；
- 横向加速度、横摆角速度和铰接角边界违反次数；
- 路径进度与任务完成率；
- 触发 MRM 的合理性。

### 8.4 实时性与工程质量

- 10 Hz 周期内端到端 P95 ≤ 100 ms；
- 独立记录 P99 和 worst-case；
- Agent 数量、模式数量增长时的计算复杂度；
- 预测失效、求解超时和输入过期时的降级行为；
- 固定 seed 下实验可复现；
- 单元测试、集成测试和回归测试可自动执行。

安全验收不能仅依赖平均性能或平均预测误差。对确定性测试集中的碰撞和包络约束，应要求零漏检；对真实数据统计结果，则必须同时报告样本数、置信区间和适用范围。

---

## 9. 风险与开发边界

### 必须避免

1. **不直接复制原 ISA-MPC 作为卡车规划器。** 原模型没有挂车状态和动态包络。
2. **不将 IMM 后验概率等同于安全概率。** 模式概率必须经过校准，且模型失配仍然存在。
3. **不把 GMM 等值线矩形当成精确概率占用。** 原方法的密度归一化和整体包围盒会损失概率及多模态几何信息。
4. **不把顺序 Priority Sort 称为联合博弈求解。** 它是基于优先级的顺序交互耦合。
5. **不以修改车辆长度替代半挂动力学。** 牵引点、挂车姿态、内轮差和外摆都必须显式建模。
6. **不以 HighD 离线回放替代卡车闭环验证。**
7. **不在没有依赖锁定、许可证确认和自动化测试前，将研究 Notebook 代码直接部署到车端。**

### 建议保持的范围

本轮开发的目标是建立可插拔的 **Interaction-aware Prediction & Safety Constraint Layer**。不重新开发感知、不重写 NN 主预测器、不替换 Dynamic MINCO、不再并行建设第二套完整 MPC，也不把本仓库扩展成通用多智能体博弈平台。

---

## 10. 第一轮实际开发任务

建议按以下顺序启动，不并行扩大研究范围：

| 顺序 | 任务 | 优先级 | 完成标志 |
|---|---|---|---|
| 1 | 冻结原始 commit，复现 CASE 1 和 CASE 4 | P0 | 关键图件、模式概率和运行时间可复现 |
| 2 | 对 IAIMM-KF 执行只读代码审查 | P0 | 模式更新、协方差和采样问题有明确结论 |
| 3 | 定义统一 AgentState / MultiModalPrediction 契约 | P0 | NN 与 IMM 输出同一接口 |
| 4 | 抽离 IMM 与多模态 Occupancy 模块 | P0 | 不依赖 Notebook 即可单测 |
| 5 | 完成 NN 主预测 + IMM fallback 的离线对照 | P1 | 有校准、覆盖率和分歧报告 |
| 6 | 完成半挂几何与 Swept Envelope | P0 | 内轮差、外摆和路沿测试通过 |
| 7 | 接入 OT-MPC / Dynamic MINCO | P1 | 约束可消费、失败可降级 |
| 8 | 在 HR / nuPlan / 卡车专项场景进行回归 | P1 | 输出安全、规划和实时性报告 |

**首个可交付版本（MVP）不需要实现新的 MPC。** 只需要做到：输入周围车辆状态和 NN 预测，IMM 在必要时提供 fallback，输出可信的多模态占用与半挂卡车可消费的时空安全约束，并能在离线回放中完成可复现验证。

---

## 11. 关键源码索引

- [README — 论文与实验说明](README.md)
- [IAIMM_KF.py — IMM/KF、模式概率与不确定性估计](Implementation/CASE_1_ISAMPC_SIM/IAIMM_KF.py)
- [ISA_MPC.py — GMM Occupancy、速度投影与 Moving Target MPC](Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py)
- [Initialization_SV.py — 周围车辆模式初始化](Implementation/CASE_1_ISAMPC_SIM/Initialization_SV.py)
- [Initialization_EV.py — 原始自车模型与 MPC 初始化](Implementation/CASE_1_ISAMPC_SIM/Initialization_EV.py)
- [SC_MPC.py — Scenario MPC 对照实现](Implementation/CASE_2_SCMPC_SIM/SC_MPC.py)
- [Driver_Model.py — 人工驾驶车辆模型](Implementation/CASE_3_ISAMPC_SIM/Driver_Model.py)
- [CASE 1 Notebook](Implementation/CASE_1_ISAMPC_SIM/main.ipynb)
- [CASE 3 Notebook](Implementation/CASE_3_ISAMPC_SIM/main.ipynb)
- [CASE 4 HighD Notebook](Implementation/CASE_4_ISAMPC_HDDATA_SIM/main.ipynb)
- [Policy vs Sequence Optimization](policy-vs-sequence-optimization)

---

## 12. 最终建议

该仓库值得继续开发，但应当**抽取预测与安全约束思想，而不是继承它的整套乘用车规划器**。

最有价值的技术资产是：

1. IMM-KF 对周围车辆离散行为模式的贝叶斯估计；
2. 多模态预测不确定性到障碍物占用的转换；
3. 预测结果对安全速度和规划约束的反馈机制。

最重要的改造是：

- 将固定车道 IMM 扩展为道路拓扑条件下的 Bayesian fallback；
- 将单矩形 GMM Occupancy 改造成时序多模态占用集合；
- 将乘用车单刚体安全约束改造成 49 t 半挂卡车的双刚体动态包络；
- 将安全约束接入现有 OT-MPC / Dynamic MINCO，并保留 GaeaRT Safety Manager 的最终门禁。

最终目标不是再造一个 ISA-MPC，而是建立一个能为神经网络预测提供独立模型兜底、为半挂卡车规划提供可信时空安全约束的工程模块。
