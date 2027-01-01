# G1 原始 ISA-MPC / SC-MPC 算法只读数学审查与问题清单报告

> 日期：2027-01-01  
> 阶段：G1（原始算法只读审查，**严禁修改任何原始代码**）  
> 仓库：`Claude-Samson/interaction-safety-aware-motion-planning`  
> 分支：`feat/isa-mpc-original-reproduction`  
> 审查基线：`3c72e0248cc16d40960692e456d3d5a30eeeb977`（原始源码零改动，G0 CASE 1–4 已签收 PASS，见 [G0_REPRODUCTION_SUMMARY_REPORT.md](../reproduction/G0_REPRODUCTION_SUMMARY_REPORT.md)）  
> 配套只读数值验证脚本：[g1_quantitative_audit.py](../reproduction/scripts/g1_quantitative_audit.py)

---

## 0. 审查结论总览

本次 G1 逐行审阅了 CASE 1–4 全部核心源码（`IAIMM_KF.py`、`ISA_MPC.py`、`SC_MPC.py`、`Initialization_SV.py`、`Initialization_EV.py`、`Driver_Model.py`、`CAM.py` 及 4 份 `main.ipynb`），结合 G0 实测归档数据（`solver_status.csv`、`timing.csv`、`State_EV_LOC.npy`）进行数学推导与反例定位，共确认 **14 项问题与结构性发现**，严格按四类定性区分：

| 分类 | 数量 | 代表性问题 ID | 说明 |
|---|---:|---|---|
| **确定的实现错误（Bug）** | 6 | `G1-01`, `G1-02`, `G1-03`, `G1-04`, `G1-05`, `G1-06` | 与作者自身数学定义或 Python/NumPy 语义直接矛盾，产生错误协方差、错误单位、越界/遗漏或静默坏解 |
| **数值风险（Numerical Risk）** | 3 | `G1-07`, `G1-08`, `G1-09` | 概率下溢除零风险、空轮廓崩溃、非凸 QCQP 不可行与松弛变量隐性放宽安全边界 |
| **设计限制（Design Limitation）** | 4 | `G1-10`, `G1-11`, `G1-12`, `G1-13` | 算法建模本身的理论边界（非代码 bug），直接决定 Phase 1–3 架构升级方向 |
| **待数据验证假设（Empirical Hypothesis）** | 1 | `G1-14` | 需在 HighD / HR / nuPlan 数据上用 NLL、Brier、ECE 与 GT Coverage 实证检验的统计假设 |

### 对 PM 提出的三个核心科学问题的直接回答

1. **IMM 的模式概率是否具有统计意义？——否（在当前实现中不具备校准的后验概率语义）。**
   - 代码层面：`G1-01`（`p_bar.append` 缩进错位）导致车道 2/3 车辆的 IMM 先验协方差 `p_bar[i]` 变为**零矩阵或错位模式协方差**，直接扭曲 Kalman 新息协方差 $S_k^{(i)}$ 与观测似然；
   - 数学层面：`G1-10` 证明原代码将行为代价伪观测 $\text{ActPse}_i$ 拼入高斯似然时，因协方差设为 $0.1\cdot\text{ActPse}_i$ 且残差设为 $\sqrt{\text{ActPse}_i}$，其指数项恒为 $-\frac{1}{2}\cdot\frac{\text{ActPse}_i}{0.1\cdot\text{ActPse}_i} = -5$（对所有模式完全相同，归一化时被精确抵消！），实际仅等价于给似然乘以启发式因子 $1/\sqrt{\text{ActPse}_i}$。因此输出 $\mu_k$ 只能视为**启发式模式置信分数**，绝不能直接解释为真实行为概率或碰撞概率。
2. **原始 GMM Occupancy 是否损失了多模态拓扑？——是（双重失真：概率密度失真 + 单 AABB 拓扑坍塌）。**
   - `G1-11`：`ISA_MPC.py:219` 在混合前对每个高斯分量执行峰值归一化 `Pd / np.max(Pd)`，破坏了 $\int p_h(x,y)\,dx\,dy = 1$ 的概率密度归一化，使高方差模式获得成倍虚增的质量权重；且 `epsilon * np.max(Pro_den)` 是相对峰值阈值而非置信概率分位（HPD）。
   - `G1-11`：`ISA_MPC.py:235-244` 将 `find_contours` 提取出的所有分离等值线求全局 `min/max`，压缩为**单个轴对齐矩形（AABB）**，把本可安全穿行的模式间空隙填成障碍物，且忽略了变道场景中强烈的 $x\text{–}y$ 协方差相关性。
3. **原始优先级机制是否真的实现了多 Agent 交互？——否（本质为启发式单向顺序耦合，非联合博弈均衡）。**
   - `G1-12`：`Priority_Sort` 仅按恒速外推终端位置 $x_0 + v_x N T_s$ 排序后顺序求解，高优先级车辆完全不知道低优先级车辆（含 EV）的计划响应；且 `ISA_MPC.py:127` 显式过滤掉所有位于自车后方（$x_{\text{SV}} < x_{\text{EV}}$）的车辆，无法表达自车变道与邻道后车加速/让行的双向博弈。

---

## 1. 原始算法完整数据流（CASE 1 主链路）

```mermaid
flowchart TD
    Y["观测 Y[k] (x, vx, y)"] --> SORT["Priority_Sort.Sort<br/>按 x0 + vx*N*Ts 排序"]
    SORT --> LOOP{"按优先级遍历 N_Car 辆车"}
    LOOP -->|"SV3 (k>=kb)"| CAM["CAM.Final_Return<br/>恒减速度模型"]
    LOOP -->|"其他 SV"| IMM1["IAIMM_KF.Fusion_Prim_Speed<br/>[G1-01 p_bar缩进错位]"]
    IMM1 --> KF["IAIMM_KF.KalmanFilter<br/>各激活模式线性卡尔曼更新"]
    KF --> QCQP["IAIMM_KF.ProjectSpeed<br/>[G1-06 非凸QCQP 43-52次不可行未检查]"]
    QCQP --> PSE["ActPse 伪观测 + 似然更新<br/>[G1-10 指数项恒为-5抵消]"]
    PSE --> SAMP["EstimateUncertainty<br/>[G1-03 randint遗漏末项, K=30]"]
    SAMP --> OBST["写入 Obst_k / X_Po_All_k / MU_k / X_Var_k / Y_Var_k"]
    CAM --> OBST
    LOOP -->|"EV (index_EV=5)"| OCC["ISA_MPC.SafetyAwareOccupancy<br/>[G1-11 仅看前方车 + 峰值归一化 + 单AABB坍塌]<br/>[G1-04 网格缩放/len(dx)]"]
    OBST --> OCC
    OCC --> EVQP["ISA_MPC.ProjectSpeed (凸QP)<br/>计算各候选车道安全参考速度"]
    EVQP --> EVMODE["EV 行为模式选择<br/>L_i = 1 / sqrt(ActPse_i)"]
    EVMODE --> MTMPC["ISA_MPC.contruct_MT_MPC (IPOPT)<br/>[G1-09 无界松弛rho, Q7=0.055; 无y边界约束]"]
    MTMPC --> V2G["ISA_MPC.V2G<br/>[G1-02 sin(phi)+beta 括号错位]"]
```

---

## 2. 分模块深度数学审查

### 2.1 IAIMM-KF / Bayesian Mode Estimation（对应路线图 §5.1）

1. **模式转移矩阵与归一化约定**（`IAIMM_KF.py:539-578`）：
   - `ProTrans(Pos_k_1, Pos_k)` 按 `(前一帧车道, 当前帧车道)` 返回 $7\times 7$ 行随机矩阵（`Pr[j, i] = P(m_k=i | m_{k-1}=j)`），各激活子块行和均为 $1.0$，与 `c[i] = mu_k_1 @ Pr[:, i]` 方向一致。
   - **限制**：`ProTrans` 仅覆盖相邻车道跳转（`|Pos_k - Pos_k_1| <= 1`）。若因定位跳变或漏帧导致 `1 -> 3` 或 `3 -> 1`，`Pr` 返回**全零矩阵**，随后 `c` 全为 0，在 `IAIMM_KF.py:306` 触发 `0 / 0 = NaN` 崩溃。
2. **IMM 状态与协方差混合公式——发现 P0 致命实现错误（`G1-01`）**：
   - 标准 IMM 混合公式为：
     $$\bar{x}_{k-1|k-1}^{(i)} = \sum_j \mu_{k-1|k-1}^{(j|i)} \hat{x}_{k-1|k-1}^{(j)}, \quad \bar{P}_{k-1|k-1}^{(i)} = \sum_j \mu_{k-1|k-1}^{(j|i)} \Big( P_{k-1|k-1}^{(j)} + (\bar{x}^{(i)} - \hat{x}^{(j)})(\bar{x}^{(i)} - \hat{x}^{(j)})^\top \Big)$$
   - 代码在 `IAIMM_KF.py:66-72` 确实写出了均值差外积项 `(np.array([X_k_k]).T)@(np.array([X_k_k]))`，**但第 72 行 `p_bar.append(temp_p)` 错误地缩进在了内层 `for j in range(N_M):` 循环体内部**（CASE 1:72、CASE 2:67、CASE 3:72、CASE 4:72 全部存在！）：
     ```python
     for i in range(N_M):
         if c[i] != 0:
             temp_p = np.zeros((DSV, DSV))
             for j in range(N_M):
                 if mu_k_1[j] != 0:
                     X_k_k = x_bar[i] - x_hat_k_1[j]
                     temp_p = temp_p + Pr[j, i]*mu_k_1[j]/c[i]*(p_k_1[j] + (np.array([X_k_k]).T)@(np.array([X_k_k])))
                 else:
                     temp_p = temp_p + 0
                 p_bar.append(temp_p)   # <-- BUG: 缩进在 for j 内，每次激活模式追加 7 次！
         else:
             p_bar.append(None)
     ```
   - **直接数学后果**：
     - 当车辆在 **Lane 1**（激活 `m0, m1`）：`len(p_bar) = 2×7 + 5 = 19`（非 7）。`KalmanFilter` 读取 `p_bar[0]` 仅含 `j=0` 部分和（丢失 `j=1`）；读取 `p_bar[1]` 实际拿到的是 **模式 0 在 `j=1` 后的和**（错把模式 0 的协方差当成模式 1 的协方差）！
     - 当车辆在 **Lane 2**（激活 `m2, m3, m4`）：`p_bar[0]=None, p_bar[1]=None`，而 `i=2` 循环时 `j=0,1` 均满足 `mu_k_1[j]==0`，因此 `p_bar[2]`（`j=0`）与 `p_bar[3]`（`j=1`）均为**全零矩阵 $\mathbf{0}_{6\times 6}$**，`p_bar[4]` 仅为模式 2 的 `j=2` 部分和！
     - 当车辆在 **Lane 3**（激活 `m5, m6`）：`p_bar[0..4]=None`，`i=5` 循环中 `j=0,1` 对应 `mu_k_1[j]==0`，因此 `p_bar[5]` 与 `p_bar[6]` **全部是全零矩阵 $\mathbf{0}_{6\times 6}$**！
   - 也就是说，**Lane 2 与 Lane 3 车辆的卡尔曼先验协方差递推在每一步都被强制归零为 $0 + Q$，完全丧失了多步协方差传播与模式间均值差展宽项！**
3. **Kalman 更新数值稳定性**：
   - `IAIMM_KF.py:126` 使用非对称简化公式 `(I - K H) P` 而非 Joseph 形式 `(I - K H) P (I - K H)^T + K R K^T`，且 `Q[5, 5] = 0`（横向加速度过程噪声为 0），叠加 `R = 1e-5 * I_3`，长期递推易损失对称半正定性；
   - `IAIMM_KF.py:304` 使用 `np.exp(-0.5 * d^2) / sqrt(det(2*pi*S))` 直接在线性空间计算似然，未做 log-sum-exp 稳定化。若出现大机动或离群观测使所有激活模式马氏距离 $d_i^2 > 1490$，全部 `L[i]` 下溢为 `0.0`，`mu_k = c * L / (c @ L)` 将直接产生 `NaN`（`G1-07`）。
4. **行为代价伪观测 `ActPse` 对似然的真实数学作用（`G1-10`）**：
   - `IAIMM_KF.py:302-304` 构造增广残差 $\tilde{y}_{\text{aug}}^{(i)} = [\tilde{y}_k^{(i)}; \sqrt{J_i}]$ 与分块对角协方差 $S_{\text{aug}}^{(i)} = \text{blkdiag}(S_k^{(i)}, 0.1 J_i)$，其中 $J_i = \text{ActPse}_i > 0$。
   - 展开高斯似然得：
     $$L_i = \underbrace{\frac{\exp\!\left(-\tfrac{1}{2}\tilde{y}_k^{(i)\top} S_k^{(i)-1}\tilde{y}_k^{(i)}\right)}{\sqrt{\det(2\pi S_k^{(i)})}}}_{L_i^{\text{KF}}} \cdot \underbrace{\exp\!\left(-\frac{1}{2}\frac{(\sqrt{J_i})^2}{0.1\,J_i}\right)}_{=\,e^{-5}\ \text{(常数！)}} \cdot \frac{1}{\sqrt{0.2\pi\,J_i}}$$
   - 常数 $e^{-5} / \sqrt{0.2\pi}$ 在后验归一化 $\mu_k^{(i)} = c_i L_i / \sum_l c_l L_l$ 中完全约去，**因此伪观测的实际效果仅是对卡尔曼似然乘以启发式权重 $J_i^{-1/2}$**，而非统计意义上的观测条件似然。
5. **`RefPrim` 死逻辑**（`IAIMM_KF.py:76-89`）：第 77–81 行先将 `RefPrim[i]` 设为 `x_bar[i][1]`，随后第 83–89 行无条件用 `SpeedLim_Lane` 覆盖所有非 `None` 项，前期赋值完全无效。

---

### 2.2 不确定性采样（对应路线图 §5.2）

1. **采样索引上界 off-by-one 错误（`G1-03`）**：
   - `IAIMM_KF.py` 第 421、434、449、461、476、488、503、515、530 行（共 9 处）、`CASE_2/SC_MPC.py` 第 239、244 行、以及 `CASE_3/main.ipynb` Cell 12 均写作 `np.random.randint(0, len(K_set_lon) - 1)`。
   - NumPy `randint(low, high)` 语义为半开区间 `[low, high)`，导致索引 `len(K_set_lon) - 1` 永远无法被抽中。在 `Model_Parameters.mat` 中 `m0..m6` 样本数分别为 `522/218/233/447/648/899/462`，漏采率 $0.11\%\text{–}0.46\%$。
2. **纵横向参数配对与 `K_sampling=30` 方差估计噪声（`G1-14`）**：
   - 对变道模式 `m1, m2, m4, m5`，代码用同一个随机索引 `r` 同时索引 `K_set_lon[r]` 与 `K_set_lat[r]`（配对抽样），但未断言 `len(K_set_lon) == len(K_set_lat)`；
   - 对车道保持模式 `m0, m3, m6`（及变道模式越过车道线后），横向方差 `var_y` 直接硬编码为常量 `std_y**2`（不随预测时域 $h=1..25$ 增长！），而纵向方差 `var_x` 仅用 `K_sampling=30` 个样本的有偏 MLE 方差（`np.var(..., ddof=0)`）估计，导致 $\sigma_x$ 存在显著蒙特卡洛抽样抖动（相对标准误 $\approx 1/\sqrt{2(K-1)} \approx 13\%$），且全局 `np.random` 状态未注入隔离 RNG。
3. **CASE 2 SC-MPC 场景采样初始化与双闭区间缺陷（`G1-05`）**：
   - `CASE_2/SC_MPC.py:146-153`：
     - `if (cdf[h] <= Sample[j]) and (Sample[j] <= cdf[h+1]):` 两端均为闭区间，若随机值恰好命中内部边界则重复计数，可能造成 `Count_sampling` 越界抛 `IndexError`；
     - `temp_x_po = np.ones((K_SCMPC*K_sampling, N+1))` 以 `1.0` 初始化；若模式概率和因浮点舍入略小于 `1.0` 且存在 `Sample[j] > cdf[-1]`，则未被写入的行保留 `1.0 m`，直接拉偏 `np.min(temp_x_po)` 导致占用矩形左边界异常坍缩至 $x = 1.0\text{ m}$！

---

### 2.3 GMM Occupancy（对应路线图 §5.3）

1. **网格坐标缩放 off-by-one 偏差（`G1-04`）**：
   - `ISA_MPC.py:228-229`（CASE 1/3/4 均有）：
     ```python
     x = con[i][:, 0]*(np.max(dx) - np.min(dx))/len(dx) + np.min(dx)
     y = con[i][:, 1]*(np.max(dy) - np.min(dy))/len(dy) + np.min(dy)
     ```
   - `dx` 共有 `len(dx)` 个网格节点，索引范围为 `[0, len(dx) - 1]`，正确步长应为 `(max(dx) - min(dx)) / (len(dx) - 1)`（即 `hx`）。除以 `len(dx)` 使所有轮廓坐标系统性向 `min(dx), min(dy)` 偏移，在横向网格较窄（如 `len(dy) ≈ 10`）时引入高达 **10% 跨度**的中心偏移与宽度低估。
2. **空轮廓崩溃风险（`G1-08`）**：
   - `ISA_MPC.py:221` 调用 `measure.find_contours(Pro_den, epsilon * np.max(Pro_den))`，未检查 `len(con) == 0`。当 `epsilon >= 1.0`（或所有网格值相等）时 `con` 为空，第 235 行 `np.min([])` 直接抛出 `ValueError`。这也是为何 CASE 3 不得不硬编码 `elif (epsilon == 1) or (i == 3):` 绕过 `GMM_Model`——却又在 CASE 3 中引入了新 bug（`G1-06`）。
3. **CASE 3 硬编码分支丢失车辆半长/半宽膨胀（`G1-06`）**：
   - `CASE_3/ISA_MPC.py:160-175` 在 `epsilon == 1` 或 `i == 3`（硬编码 SV3）时写入 `occ_k = [x, y, 0, 0]`（`Dx=0, Dy=0`），导致 `x_position = x - 0`（把 SV 几何中心而非车尾当作障碍前沿，**安全纵向距离少算半车长 2.15 m**），且 `Sel_Matrix` 横向碰撞判据从 `w_veh` 缩减为 `w_veh/2`（少算半车宽 0.9 m）！同时 `i == 3` 硬编码在 `CASE_2/SC_MPC.py:131` 与 `CASE_3/ISA_MPC.py:125` 的规划器类内部，破坏通用性。
4. **概率密度失真、非概率 `epsilon` 与单矩形拓扑坍塌（`G1-11`）**：
   - `Pd / np.max(Pd)`（`ISA_MPC.py:219`）抹平不同方差高斯的体积差异；
   - `cov = diag(x_var, y_var)` 忽略变道斜向相关性；
   - 多条分离等值线合并为单一 AABB（`Min_x..Max_x, Min_y..Max_y`），在双模态（如“保持中车道”与“向左变道”）场景中把两车道之间的空白区域全部封死；
   - `SafetyAwareOccupancy` 仅检查 `[y_bar - Dy, y_bar, y_bar + Dy]` 三个点做车道归属（`ISA_MPC.py:148-153`），且仅处理 `Obst_k[i][0,0] >= x_EV_k`（**完全忽略自车后方相邻车道的快速来车**）。

---

### 2.4 Priority Sort / ProjectSpeed / Interaction（对应路线图 §5.4）

1. **优先级顺序耦合 ≠ 多智能体博弈（`G1-12`）**：
   - `Priority_Sort.Sort` 仅用初始恒速终端位置排序，随后顺序单向传播 `Obst_k`。改变车辆优先级会直接改变预测结果与安全速度投影。
   - **边界缺陷**：`Priority_Sort.Define_lane_location`（Notebook Cell 4）使用半开区间 `L_Bound[0] <= y < L_Bound[1]`，当 `y < L_Bound[0]` 时无分支命中，直接返回负浮点 `y`，使车辆丢失有效车道编号并退化为 `infinity` 优先级；且与 `IAIMM_KF.LookLane`（`y <= L_Bound[1]`）在车道分界线处定义不一致。
2. **`IAIMM_KF.ProjectSpeed` 43–52 次不可行 QCQP 的根因定位（`G1-09`）**：
   - G0 实证统计：全部 4 个 CASE 中，`IAIMM_KF.ProjectSpeed` 均反复出现 `Infeasible_Problem_Detected`（CASE 1/2: 43/964；CASE 3: 52/978；CASE 4: 13–14/454），迭代次数中位数 16、最高 96（成功求解中位数仅 6–7），且原代码未检查 `stats()['success']`，直接消费最后迭代值。
   - **数学根因**：
     - `IAIMM_KF.py:213` 构造纵向离散输入向量 `b = [0, K_Lon[0]*Ts^2/2, K_Lon[0]*Ts]`，导致第 1 预测步的控制增益系数 **`A[0] = sel_x @ b = 0`（精确为零）**！即 $X_{\text{EV}}(1) = B[0]$ 完全不受决策变量 $v_{\text{up}}$ 控制；
     - 约束 `H @ (l_veh**2) <= H @ (X_SV - A*v_up - B)^2`（`IAIMM_KF.py:608-612`）为**非凸二次不等式**（排除中间区间）。当两个以上高优先级车辆在预测时域内前后夹逼候选模式轨迹，或第 1 步 $B[0]$ 已落入 $|X_{\text{SV}}[0] - B[0]| < l_{\text{veh}}$ 时，问题结构性不可行或 IPOPT 陷入局部不可行驻点；
     - 对比 EV 侧 `ISA_MPC.construct_QP`（`ISA_MPC.py:462-470`），因仅约束前车且使用线性不等式 `Th_QP*v_up + l_veh/2 <= X_SV - (A*v_up + B)`（凸 QP），因此在 G0 全部 4 个 CASE 中实现 **100% `Solve_Succeeded`**。

---

### 2.5 Moving-Target MPC / IPOPT 与运动学模型（对应路线图 §5.5）

1. **`V2G` 括号错位单位错误（`G1-02`）**：
   - 存在于**全部 8 个文件**（CASE 1/3/4 `ISA_MPC.py`、CASE 2 `SC_MPC.py`、CASE 1–4 `Initialization_EV.py` 的 2D 分支）：
     ```python
     local_state[4, i]*np.sin(local_state[2, i]) + beta   # BUG: rad 直接加到 m/s^2！
     ```
     正确对应 1D 分支应为 `local_state[4, i]*np.sin(local_state[2, i] + beta)`；并且完整运动学横摆加速度还缺失向心项 $v(\dot{\psi}+\dot{\beta})\cos(\psi+\beta)$。在 G0 CASE 1–4 缓和高速场景中（`max|delta| ≤ 0.001 rad`），括号错位误差仅 `~0.001 m/s²`，而被忽略的向心项 $v\dot{\psi}$ 已达 **`0.198 m/s²`（高出两个数量级）**；若用于城市转弯/卡车大转角场景（`delta ~ 0.3 rad`），`+ beta` 错位将直接造成 `> 0.15 m/s²` 量级的符号/数值错误。
2. **MT-MPC 松弛变量与缺失约束风险（`G1-09` & `G1-13`）**：
   - `ISA_MPC.py:521-524`：安全时距约束 `v*Th_MPC - rho <= X_DV[1:] - x - l_veh/2` 引入**无上界松弛变量 `rho >= 0`**，代价权重仅 `Q7 = 0.055`（远低于速度误差权重 `Q6 = 1.0` 和加速度权重 `Q3 = 0.5`）。这使优化器可通过增大 `rho` 悄然放宽安全时距却依然返回 `Solve_Succeeded`，掩盖潜在安全裕度退化；
   - `ISA_MPC.py:517-519`：未对横向位置 `y` 施加道路/车道边界硬约束，未对横向加速度/横摆角速度施加约束，前轮转角边界高达 `±0.8 rad`（±45.8°），且 `vehicle_model`（`ISA_MPC.py:540-551`）采用小角度线性化运动学近似（`x_dot = v`, `y_dot = v*(phi + beta)`），在高速大曲率弯道或 49 t 半挂卡车（双刚体铰接）场景下完全不适用（`G1-13`）；
   - 所有 `opti.to_function` 调用均未检查返回状态，亦无超时与降级策略。
3. **CASE 3 / CASE 4 辅助脚本瑕疵（`G1-06` 附注）**：
   - `CASE_3/Driver_Model.py:42-48` 每次调用重复构造两个未使用的 `scipy.stats.truncnorm` 对象；
   - `CASE_4/main.ipynb` Cell 20 误用残留循环变量 `k=27` 写 `Ref_Lane_SV_5[k]`/`Ref_Speed_SV_5[k]`，Cell 18 误用残留 `car_index`，Cell 16/18 原地向 `Y[k]` 追加虚拟 EV 观测。

---

## 3. G1 问题总清单（Issue Register）

| Issue ID | 严重度 | 分类 | 核心源码位置 | 问题摘要 | G2 / Phase 1 处置建议 |
|---|---|---|---|---|---|
| **G1-01** | **P0** | 实现错误 | `CASE_1/3/4/IAIMM_KF.py:72`, `CASE_2/IAIMM_KF.py:67` | `p_bar.append(temp_p)` 缩进在 `for j` 内，导致 `len(p_bar)` 暴涨且 Lane 2/3 先验协方差变为零矩阵或错位模式协方差 | **G2 优先单测复现并修复**；Phase 1 新 IMM 彻底重写 |
| **G1-02** | **P0** | 实现错误 | `CASE_1/3/4/ISA_MPC.py:436/453/439`, `CASE_2/SC_MPC.py:463`, `CASE_1-4/Initialization_EV.py:122/123` | `V2G` 2D 分支 `a*sin(phi) + beta` 括号错位，且忽略向心加速度 | **G2 修复括号并单测**；Phase 3 卡车模型采用独立运动学/动力学坐标转换 |
| **G1-03** | **P1** | 实现错误 | `CASE_1/3/4/IAIMM_KF.py:421-530` (9 处), `CASE_2/SC_MPC.py:239,244`, `CASE_3/main.ipynb` Cell 12 | `np.random.randint(0, len-1)` 上界不含末项，全局 RNG 未隔离 | **G2 修复上界并注入显式 RNG** |
| **G1-04** | **P1** | 实现错误 | `CASE_1/4/ISA_MPC.py:228-229`, `CASE_3/ISA_MPC.py:245-246` | `GMM_Model` 轮廓坐标缩放除以 `len(dx)` 而非 `len(dx)-1` | **G2 修复**；Phase 2 新多模态占用模块不再依赖像素等值线反算 |
| **G1-05** | **P1** | 实现错误 | `CASE_2/SC_MPC.py:146-153` | SC-MPC CDF 采样双闭区间 + `np.ones` 初始化导致未填满行污染 `min/max` 占用边界 | **G2 修复（如保留 SC-MPC 对照）** |
| **G1-06** | **P1** | 实现错误 | `CASE_3/ISA_MPC.py:125,160-175`, `CASE_2/SC_MPC.py:131`, `CASE_4/main.ipynb` Cell 18/20 | CASE 3 `eps==1`/`i==3` 丢失车体半长/半宽膨胀；硬编码车号 `i==3`；CASE 4 Notebook 残留变量 | **G2 记录/按需修复**；Phase 1 契约禁止硬编码车号 |
| **G1-07** | **P1** | 数值风险 | `CASE_1-4/IAIMM_KF.py:126,304-306,539-578` | 线性空间似然无 log-sum-exp 易下溢除零；非 Joseph 协方差更新；跨两车道跳转返回零转移矩阵 | **Phase 1 `v0.1` IMM 强制 log-domain 更新、Joseph 形式与全连通转移矩阵** |
| **G1-08** | **P1** | 数值风险 | `CASE_1/3/4/ISA_MPC.py:221-238` | `find_contours` 空轮廓时 `np.min([])` 直接崩溃 | **G2 增补空轮廓兜底**；Phase 2 改用解析椭圆/有向多边形管 |
| **G1-09** | **P1** | 数值风险 | `CASE_1-4/IAIMM_KF.py:213,236,608-617`, `ISA_MPC.py:521-524` | `IAIMM_KF.ProjectSpeed` `A[0]=0` + 非凸 QCQP 产生 43–52 次未检查不可行解；MT-MPC 无界松弛 `rho` 权重仅 `0.055` | **G2 检查求解器状态并记录失败**；Phase 1 预测模块解耦掉原 QCQP/MT-MPC |
| **G1-10** | **P1** | 设计限制 | `CASE_1-4/IAIMM_KF.py:302-306` | `ActPse` 伪观测马氏距离恒为 10（归一化抵消），退化为 $1/\sqrt{J_i}$ 启发式加权，模式概率无统计校准保证 | **Phase 1 `v0.1` 显式区分观测似然与代价先验，引入温度缩放/概率校准与 NLL/Brier/ECE 评测** |
| **G1-11** | **P1** | 设计限制 | `CASE_1/3/4/ISA_MPC.py:127,148-153,215-244` | `Pd/max(Pd)` 破坏概率密度积分；对角协方差缺 $x$-$y$ 相关；多模态轮廓塌缩为单 AABB；忽略后方来车 | **Phase 2 `v0.2` 升级为 Mode-conditioned Occupancy Tube（保留独立多模态椭圆/多边形 + 全向周边车）** |
| **G1-12** | **P2** | 设计限制 | `CASE_1-4/main.ipynb` Cell 4 `Priority_Sort` | 单向顺序耦合而非联合博弈；`y < L_Bound[0]` 越界无处理且与 `LookLane` 边界 `<` vs `<=` 不一致 | **Phase 1–2 明确界定为 L1 Bayesian 转移 → L2 条件响应预测，不宣称博弈均衡** |
| **G1-13** | **P2** | 设计限制 | `ISA_MPC.py:517-551` | 小角度线性化乘用车运动学，无道路边界/横摆/侧向加速度约束，无挂车状态 | **Phase 3 `v0.2` 独立建立 49 t 单铰接双刚体动力学与扫掠包络，接入 MINCO/OT-MPC** |
| **G1-14** | **P2** | 待数据验证假设 | `IAIMM_KF.py:390-535`, `Model_Parameters.mat` | `K_sampling=30` 方差抖动、恒定 `std_y`、以及 HighD/HR/nuPlan 上真实轨迹覆盖率与校准误差待实证 | **Phase 1 `v0.1` 建立离线评测基准（HighD + 合成多模态 + 后续 HR/nuPlan）量化 NLL/Brier/ECE/Coverage** |

---

## 4. 宿主机实测数值反例与 HighD 覆盖率实证

以下命令在 Ubuntu 宿主机 `/home/xfyai/miniforge3/envs/isa-mpc-py310` 中只读执行，原始 `Implementation/` 零改动：

```bash
/home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python reproduction/scripts/g1_quantitative_audit.py
```

### 4.1 关键实测反例汇总

| 验证项 | 对应问题 | 实测结果 | 数学与工程含义 |
|---|---|---|---|
| **`Fusion_Prim_Speed` 协方差列表长度与范数** | `G1-01` | Lane 1: `len(p_bar)=19`（应为 7），`‖p_bar[0]‖_F=2.9394`（真值 `4.8990`）；<br>Lane 2: `len(p_bar)=25`，`‖p_bar[2]‖_F=0.0`、`‖p_bar[3]‖_F=0.0`；<br>Lane 3: `len(p_bar)=19`，`‖p_bar[5]‖_F=0.0`、`‖p_bar[6]‖_F=0.0` | **100% 实证确认**：Lane 2/3 激活模式的先验协方差被缩进 bug 置零或错位 |
| **双模态 `GMM_Model`（`y=5.625` vs `9.375`, `σ_y=0.22`）** | `G1-04`, `G1-11` | `y_bar=7.425`（较真实中点 `7.500` 偏移 `-0.075 m`），`Dy=2.874`，横向跨度 `[4.55, 10.30]`（总宽 `5.75 m`） | 既实证 `/len(dy)` 坐标偏移，也实证单 AABB 将两模态间空白安全走廊全部封死 |
| **`GMM_Model` 在 `epsilon=1.0` 下的边界行为** | `G1-08` | 直接抛出 `ValueError: zero-size array to reduction operation minimum which has no identity` | 空轮廓无兜底会导致运行时崩溃 |
| **MT-MPC 松弛变量 `rho` 实测（`Q7=0.055`）** | `G1-09` | CASE 1: `frac(>1e-3)=0.76%`, `max=4.0325 m`；<br>CASE 2: `frac(>1e-3)=0.92%`, `max=5.3528 m`；<br>CASE 3: `frac(>1e-3)=14.45%`, `max=8.7078 m` | IPOPT 虽 100% 返回 `Solve_Succeeded`，但无界松弛已静默放宽安全时距最高达 **8.71 m** |
| **CASE 4 HighD MAP 预测误差（`run_B1`）** | `G1-14` | `h=1 (0.32s)` 均值 `0.089 m`（P95 `0.281`）；<br>`h=5 (1.60s)` 均值 `0.557 m`（P95 `1.495`）；<br>`h=10 (3.20s)` 均值 `1.375 m`（P95 `3.532`）；<br>`h=15 (4.80s)` 均值 `2.230 m`（P95 `4.129`, Max `6.517`） | 作为 `v0.1` 修正版 Bayesian IMM 在 HighD 上的对照基准 |
| **CASE 4 HighD `OCC_SV`（`epsilon=0.1`）真实中心覆盖率** | `G1-11`, `G1-14` | 总覆盖率 **`790 / 1050 = 75.24%`**（False-safe **24.76%**）：<br>`h=1`: `100.0%` (`78/78`)；`h=5`: `89.4%` (`59/66`)；<br>`h=10`: `64.7%` (`33/51`)；`h=15`: **`47.2%`** (`17/36`)；`h=20`: `57.1%` (`12/21`) | 即使取最保守的 `epsilon=0.1`，3.2–4.8 s 真实轨迹覆盖率仍跌至 47%–65%，直接证伪将 `1-epsilon` 当作安全概率的误读 |

---

## 5. G1 → G2 与 Phase 1 的衔接决策

鉴于长期定位已明确为 **三层解耦的 Bayesian Interaction Prediction & Safety Constraint Framework**（见 [BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md](../BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md)），对 G2 与 Phase 1 采取最小投入、最大复用的务实策略：
1. **原始 `Implementation/` 基线继续保留为不可覆盖的对照参照**；
2. 若需进行 G2 受控修复验证（例如验证修复 `G1-01` 协方差缩进、`G1-02` `V2G` 括号、`G1-03` 采样上界、`G1-04` 网格缩放后对 CASE 1/4 的影响），**严格在独立修复分支或对照测试中逐项验证、并列归档**，不把新算法重构混入原始目录；
3. 主研发重心直接切入 **`Bayesian Interaction Prediction Core v0.1`**（见 [BAYESIAN_PREDICTION_CORE_V0_1_SPEC.md](BAYESIAN_PREDICTION_CORE_V0_1_SPEC.md)），从第一天起就在数学正确性上根除 `G1-01`、`G1-03`、`G1-07`、`G1-10`、`G1-14` 等全部核心缺陷。
