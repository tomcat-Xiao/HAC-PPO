# 基于强化学习的人工影响天气无人机局部航迹修正：可复现实验平台与结果报告

> 本报告由 `scripts/make_report.py` 根据 `outputs/raw/` 中的逐回合原始数据自动生成。所有数值均由本仓库代码实际运行得到；随机种子固定为 [101, 202, 303, 404, 505]。报告同时给出可直接写入论文的英文素材（第 10 节）。

## 摘要

针对人工影响天气作业无人机在升空奔赴播撒/增雨作业点途中遭遇高液态水含量云团、强风切变与阵风、高温湍流区和结冰区的问题，本文搭建了一个三维、部分可观测、含边缘计算时延的仿真实验平台，并提出 **Hazard-Aware Constrained PPO（HAC-PPO）** 用于在线局部航迹修正。第三轮方法在第二轮基础上进一步加入三项机制：(i) 以最差 10% 步级危险均值（**CVaR**$_{0.9}$）作为奖励侧尾部 shaping，CMDP 代价通道只计二值侵入事件（$d=0.015$），二者不重复计入；(ii) 由最近 5 帧机载扫描驱动的轻量 **GRU 危险场预测器**，先监督预训练后冻结，为策略提供前向预测；(iii) 对云团形态、LWC/EDR、切变/阵风与传感器噪声做 **域随机化**。同时新增 **PPO + 同一安全层** 与 **PPO + 同一安全层 + 同一预测器** 基线，以分离“算法增益”“安全投影”和“预测器”三者的贡献。全部策略仅使用带噪声、带延迟的机载前向雷达/激光测风扫描，不使用全局真值。

评估采用**配对设计**：所有方法在同一批场景、同一初始条件（common random numbers）上运行，主方法 10 个种子 × 10 回合，用配对 Wilcoxon 符号秩检验 + Holm 校正（家族大小为全部非参考方法数）。主对比中，HAC-PPO 的成功率 **0.910**、侵入率 **0.035**、CVaR$_{0.9}$ 危险 **0.336**、最差 5% 净距 **0.406 km**、最小净距 **0.376 km**、能耗 **81.2 Wh**；PPO + 同一安全层为 **0.900 / 0.024 / 0.307 / 0.564 km**；PPO + 同一安全层 + 同一预测器为 **0.880 / 0.026 / 0.288 / 0.597 km**。RRT*/MPC/A* 的成功率为 **0.970 / 0.970 / 0.960**，但最小净距分别只有 **0.279 / 0.124 / 0.313 km**，MPC 的侵入率为 **0.069**。因此 HAC-PPO 的定位仍是**低算力、可机载实时部署的在线局部修正策略**；其相对 PPO+安全层的差异是否显著，严格按配对检验结果在 9.2 节如实报告。**需要明确指出：域随机化没有解决 OOD 侵入率问题——HAC 在高 LWC/组合分布下仍为 0.099/0.098（v2 为 8.8%/8.3%），且 OOD 成功率低于 PPO+安全层。** **R1 统计口径修正后：5 个安全指标 × 8 个非参考方法共 40 个比较，Holm 校正（家族=8）后仅 0/40 个达到 p<0.05（最小 p=0.078）；HAC 与 PPO+同一安全层的所有安全指标差异均不显著，HAC 相对 MPC/RRT* 在旧口径下的显著优势在家族校正后也全部消失。** 所有结果、图表和 LaTeX 表格可一键复跑。

## 1. 问题设定与贡献

### 1.1 任务

无人机从地面站起飞，沿标称航线飞往作业点；航线上存在可被机载前向传感器局部感知的危险空域。控制器只允许在标称航线附近的“局部管”内修正，不进行全局重规划。任务成功定义为：在 450–850 s 作业窗口内到达目标点 0.60 km（水平）/0.15 km（垂直）范围，且不发生坠地/越界。

### 1.2 主要贡献

1. 构建了包含 LWC 云团、结冰、风切变、阵风、EDR 湍流、高温羽流与地形的三维程序化场景生成器，参数范围有物理/文献依据。
2. 建立了“机载感知 → 边缘推理 → 局部修正 → 飞控执行”的闭环 MDP，把传感器延迟、动作延迟、控制周期和推理耗时显式纳入状态转移。
3. 提出 HAC-PPO：约束 PPO + 安全投影 + 平滑正则/速率限制 + 轻量气象编码器，并给出约束满足性与平滑性的分析思路。
4. 与 APF、DWA/VO、A*、RRT*、MPC、普通 PPO 在统一部分可观测条件下比较；完成消融、跨分布泛化、噪声/风扰/时延鲁棒性、5/10/20 Hz 实时性与 INT8 量化实验。
5. 输出逐回合 CSV/JSON、300 dpi PDF/PNG、LaTeX 表格与英文写作素材，固定种子、一键复跑。

## 2. 边缘计算系统架构

系统按“机载感知—边缘推理—局部修正—飞控执行”组织（图 `fig_system_architecture`）：

- **机载感知**：前向气象雷达/激光测风、IMU、GNSS、空速管；输出带噪声、丢检和延迟的局部危险/风/温度栅格。
- **边缘推理**：机载边缘模块运行轻量 CNN 气象编码器与 HAC-PPO 策略，并执行安全投影层；不依赖地面站。
- **局部修正**：输出航向角速率、爬升角速率与速度修正的残差指令，叠加到无危险感知的标称航迹跟踪先验上。
- **飞控执行**：内环 50 Hz 姿态/速度控制；外环局部修正按标称 1 Hz 运行，实时性实验推到 5/10/20 Hz。

**时延建模**：设控制周期为 Δt，策略在 t 时刻产生残差动作 a_t，经 d_a 步延迟后执行；传感器扫描经 d_s 步延迟后进入观测。本平台默认 d_a=d_s=1（1 s），实时性实验通过注入 50–200 ms 推理/通信延迟并换算为额外步数。推理耗时与动作延迟均进入 MDP 状态转移，而不是事后分析。

> **硬件诚实声明**：本机没有 NVIDIA Jetson 类边缘设备，也未做任何真实机载飞行实验。所有时延均为在 host CPU（Intel i9-13900K，单线程）上的实测值；表中“3× 边缘估计”只是把实测值乘以 3 的保守折算假设，已明确标注为估算，不能视为硬件实测。

## 3. 三维大气环境建模

### 3.1 坐标与场景

仿真域为 18 km × 16 km × 5 km（x×y×z），起点 (1, 0, 0.8) km，目标 (16, 0, 2.2) km。地形由 4 个高斯山丘组成，避开标称航线；云团为各向异性高斯胞，部分位于航线附近以形成真实冲突。

### 3.2 场模型

- **LWC 场**：$L(\mathbf{x})=\sum_k L_k \exp[-\tfrac12((x-c_{x,k})^2/r_{x,k}^2+\cdots)]$，峰值按对数正态采样，范围 0.25–3.5 g/m³。
- **温度场**：ISA 近似 $T=T_0-6.5z+\Delta T_{inv}+\Delta T_{cell}$，地面 15±3 °C，逆温 0–2.5 K，低层热羽流 +10–16 K。
- **风场**：幂律边界层 $U(z)=U_{ref}(z/z_{ref})^\alpha$，叠加浅层切变 $A_s\tanh((z-z_s)/w_s)$、云团环流/下洗、两组行波阵风与 OU 湍流。垂直风切变通过中心差分计算。
- **湍流**：EDR 背景对数正态（中位数约 0.084 m$^{2/3}$/s），云团内峰值至 0.7；速度扰动幅度随局地 EDR 调制。
- **危险严重度**：$h=\max(h_{LWC},h_{ice},h_{turb},h_{shear},h_{heat})\in[0,1]$。$h>0.5$ 记为侵入，$h>0.8$ 记为严重侵入；结冰由 LWC 与 $T\in[-20,0]^\circ$C 共同决定。

参数及依据见 `outputs/tables/table_scenario.tex` 与报告表 1。

## 4. 无人机动力学、能耗与降额

采用三自由度质点模型，状态 $\mathbf{s}=[x,y,z,\psi,\gamma,V,E,\eta_{ice}]$：

$$
\dot x=V\cos\gamma\cos\psi+W_x,\quad
\dot y=V\cos\gamma\sin\psi+W_y,\quad
\dot z=V\sin\gamma+W_z,
$$
$$
\dot\psi=\omega,\quad \dot\gamma=q,\quad \dot V=a,
$$

其中 $|\omega|\le g\tan\phi_{max}/V$，$|\gamma|\le\gamma_{max}$，$V\in[V_{stall},V_{max}]$。执行器一阶滞后 $\tau_\psi=\tau_\gamma=2$ s、$\tau_V=3$ s。

能耗：
$$
P=\frac{P_{parasite}+P_{induced}}{\eta_{prop}}+\frac{mgV\sin\gamma}{\eta_{prop}},
\quad
P_{parasite}=\tfrac12\rho V^3 S C_{D0},\quad
P_{induced}=\frac{2(mg)^2}{\rho V S\pi AR e}.
$$

结冰使 $C_{L,max}$ 最多下降 25%、$C_{D0}$ 最多增加 45%、最大爬升率下降 30%；高温（$T>30^\circ$C）使爬升能力下降 12%、功率增加 8%。这些降额直接进入动力学与能耗，而不是仅作为指标。

## 5. 部分可观测与 MDP

### 5.1 机载传感器

前向扇区：距离 2.5 km，方位 ±35°，俯仰 ±15°，9×3×4 栅格。每个栅格点返回危险严重度、三维风与温度，叠加距离相关高斯噪声、2% 丢检与 1 步延迟。策略观测：

- `weather`：8×3×9 张量（4 个距离环的危险度 + 3 维风 + 温度）；
- `state`：27 维（航线进度、横/垂向偏差、高度、速度、航迹角、航向误差、目标距离、地形净空、结冰、热降额、能量、时间、上一动作、延迟队列动作、前向最大危险、局地风、标称动作）。

策略从不接收全局云场/风场真值；全局场只用于动力学、奖励/代价和评估。

### 5.2 残差动作与 MDP

为提升样本效率并贴合“局部修正”语义，策略输出叠加在无危险感知的标称航迹跟踪先验上：

$$
\mathbf{a}^{cmd}=\mathrm{clip}\big(\mathbf{a}^{nom}+\mathbf{a}^{res},-1,1\big),
\quad
\mathbf{a}^{nom}=\big[\mathrm{clip}(\epsilon_\psi/0.5),\mathrm{clip}(\Delta\gamma/0.18),\mathrm{clip}((25-V)/5)\big].
$$

所有学习策略共享平台级执行器约束：指令速率限制 $\|\mathbf{a}^{cmd}_t-\mathbf{a}^{cmd}_{t-1}\|_\infty\le0.50$、地形包线保护（净空低于 0.45 km 时强制爬升）、速度下限（$a^{cmd}_V\ge0.70$，即目标空速不低于约 28.5 m/s）以及距目标 1.5 km 时的终端恢复（残差衰减到 0.10，由标称纯追踪接管）。这些是飞行器可飞性约束，对普通 PPO 同样开启，避免把“低层控制失效”误读为算法差异；HAC 的差异仅在安全投影、代价约束、平滑正则与气象编码器。

训练阶段另有两项：危险课程（训练前 60% 将航线危险胞数量缩放到 35%–100%、LWC/EDR 中位数缩放到 65%–100%，之后恢复完整分布）与目标势函数奖励 $r^{goal}_t=\phi(d_{t-1})-\phi(d_t)$，用于抑制“绕远但不前进”的局部最优。

### 5.3 奖励与代价

奖励包含：航线进度、目标势函数进度、危险惩罚、前向近距危险（前瞻）惩罚、几何净空软屏障、能耗、动作变化、动作幅值、局部管偏差、时间惩罚、成功/窗口奖励与坠地惩罚。**CMDP 代价通道只定义危险侵入事件**
$$
c_t=\mathbf{1}\big[h(\mathbf{x}_t)>\tau\big],\qquad \tau=0.5,
$$
约束为每步平均代价 $\frac{1}{T}\sum_t c_t\le d=0.015$，即侵入率不超过 1.5%；这与评估指标中的侵入率定义完全一致，乘子按该平均代价更新，因此代价量纲与 $d$ 对齐。**但必须诚实指出：在域随机化训练分布下 $d=0.015$ 过于严格，10 个主方法种子里多数乘子达到上限 2.0（平均 $\bar\lambda=1.954$），训练末期平均代价约 0.094，约束并未被满足；部署评估的侵入率为 0.035，同样高于 1.5%（见第 11 节）。**

CVaR 不进入代价通道，而是作为**奖励侧的分布型 shaping**：
$$
r_t\leftarrow r_t-\beta\big[\tilde{c}_{\alpha,t}-b\big]_+,\qquad
\tilde{c}_{\alpha,t}=\frac{1}{|\mathcal{T}_t|}\sum_{i\in\mathcal{T}_t} h(\mathbf{x}_i),
$$
其中 $\mathcal{T}_t$ 是到 t 时刻为止最差 $(1-\alpha)$ 比例的步级危险集合（因果、只用历史），$\alpha=0.9$、$\beta=0.5$、$b=0.50$。这样约束只计数“是否侵入”，CVaR 只惩罚“尾部严重度”，二者不是同一量的重复计入；奖励中的瞬时危险惩罚 $-\eta h$ 是稠密 shaping，CVaR 是分布型 shaping，`no_cvar` 消融把 $\beta$ 置 0。所有变体的评估额外报告 episode 级 CVaR$_{0.9}$ 危险、CVaR$_{0.9}$ 净距与最差 5% 净距。

## 6. HAC-PPO 方法

### 6.1 约束 PPO

令 $J_r(\pi)$ 为折扣回报，$J_c(\pi)$ 为折扣危险代价。求解
$$
\max_\pi J_r(\pi)\quad\text{s.t.}\quad J_c(\pi)\le d.
$$
拉格朗日函数 $L(\pi,\lambda)=J_r(\pi)-\lambda(J_c(\pi)-d)$，$\lambda\ge0$。策略梯度使用
$$
\nabla_\theta L=\mathbb{E}[\nabla_\theta\log\pi_\theta(\mathbf{a}|\mathbf{s})(A_r-\lambda A_c)],
$$
其中 $A_r,A_c$ 分别由奖励与代价的 GAE 得到。乘子按对偶上升更新：
$$
\lambda\leftarrow\big[\lambda+\eta_\lambda(\bar c-d)\big]_+.
$$
与普通 PPO 的本质区别：普通 PPO 把危险折进奖励（固定权重），其危险水平随奖励尺度与场景漂移；HAC-PPO 将危险作为**独立代价通道**，由对偶变量自适应调节，在训练中自动寻找“任务收益—危险暴露”的 Pareto 点。实际实现中乘子有上限 2.0；R1 结果显示多数种子饱和（平均 $\bar\lambda=1.954$），所以本文只报告经验侵入率，不宣称约束满足。

### 6.2 安全投影/恢复层

在每次执行前，以当前延迟扫描为输入，对候选动作集 $\mathcal{A}$ 做 3 步短时预测（危险度按 1.8 倍膨胀以补偿稀疏感知），定义风险
$$
R(\mathbf{s},\mathbf{a})=\max\big(\max_k h(\mathbf{x}_k),0.65\,\mathrm{mean}_k h(\mathbf{x}_k)\big)+\mathbb{I}[d_{terrain}<h_{min}]\cdot\text{penalty}.
$$
安全集 $\mathcal{A}_{safe}(\mathbf{s})=\{\mathbf{a}:R(\mathbf{s},\mathbf{a})\le\epsilon,\ d_{terrain}(\mathbf{s}^+)\ge h_{min}\}$，投影
$$
\mathbf{a}^{safe}=\arg\min_{\mathbf{a}\in\mathcal{A}_{safe}}\|\mathbf{a}-\mathbf{a}^\pi\|^2+\rho\,\text{progress penalty}.
$$
若无候选满足约束，则取风险最小者。候选集包含标称动作及 17 个转向/爬升/速度扰动。该层只用机载扫描与机载地形数据库，不用全局真值。

### 6.3 平滑层

- 奖励中的动作变化惩罚与策略均值平滑损失
$$
\mathcal{L}_{smooth}=\mathbb{E}\big[\|\mu_\theta(\mathbf{s}_t)-\mu_\theta(\mathbf{s}_{t-1})\|^2\big];
$$
- 指令速率限制 $\|\Delta\mathbf{a}\|_\infty\le0.50$；
- 评估指标中的 jerk 与曲率。

### 6.4 轻量气象编码器

8×3×9 传感器张量经两层 3×3 卷积（8→16→32）与全局池化得到 32 维气象嵌入，再与 27 维状态嵌入拼接，进入 256×256 MLP。该编码器仅约 0.1 M 参数、约 0.25 M MACs，适合机载部署。

### 6.5 机载危险场预测器

策略额外接收最近 5 帧 8×3×9 传感器张量组成的历史。一个轻量 GRU 预测器（每帧 216 维→64→48，GRU 隐层 48，输出 108 维，即下一帧 4 个距离环的危险度）先在与训练同分布的随机动作回放上做监督预训练（MSE 回归下一帧危险环），随后冻结；其 108 维预测向量与 32 维气象嵌入、64 维状态嵌入拼接进入策略主干。该预测器约 38.8 k 参数、0.11 M MACs，单线程 host CPU 时延见 9.7 节。`no_predictor` 消融移除历史输入与预测器。

### 6.6 域随机化

训练分布在每个 episode 上随机化：云胞数量 ×U(0.75,1.4)、云胞半径 ×U(0.7,1.5)、LWC 中位数 ×U(0.6,1.8)、EDR 中位数 ×U(0.7,1.6)、切变指数 ×U(0.7,1.6)、切变方向增益 ×U(0.7,1.8)、阵风幅值 ×U(0.5,2.0)，机载传感器噪声尺度 ×U(0.5,2.0)。评估始终回到名义分布与固定的 OOD 分布，因此域随机化只改变训练覆盖，不改变评价口径。`no_dr` 消融关闭上述随机化。

### 6.7 约束满足性与安全性分析思路

1. **单步投影可行性**：若 $\mathcal{A}_{safe}(\mathbf{s})\neq\varnothing$，投影动作使预测风险 $\le\epsilon$ 且地形净空 $\ge h_{min}$。在预测模型与真实一步转移误差有界（$\|\hat f-f\|\le\delta$）且风险函数 $L_h$-Lipschitz 时，真实一步风险满足 $R\le\epsilon+L_h\delta$。
2. **对偶收敛**：在 CMDP 满足 Slater 条件、策略类可参数化且步长满足 Robbins–Monro 条件时，$\lambda_t$ 收敛到使约束紧的乘子；实际中使用裁剪与有限步训练，只能给出经验约束满足，不能宣称零违反。
3. **平滑性**：速率限制直接给出 $\|\mathbf{a}_t-\mathbf{a}_{t-1}\|_\infty\le r_{max}$；在动力学 Lipschitz 条件下，位置/速度的高阶差分有界，因此 jerk 有上界 $O(r_{max}/\Delta t^2)$。这是“有界平滑”，不是“零 jerk”。
4. **部分可观测/延迟**：由于传感器延迟与丢检，上述保证只在“已知/可观测”区域内成立；对未知区域采用乐观假设（危险=0），因此不能给出全局硬安全保证。本文用侵入率、最小净距和延迟鲁棒性实验来量化这一差距。

## 7. 基线

- **APF**：目标引力 + 机载危险栅格斥力 + 地形斥力，带前向半空间筛选与卡死逃逸。
- **DWA/VO**：在转向/爬升/速度窗口内采样 31 个候选，8 步前向预测，代价含目标距离、危险、净空、平滑与速度。
- **A***：每 20 步在 ±3 km 局部栅格上重规划，栅格危险由机载扫描查询，26 邻域，纯追踪执行。
- **RRT***：每 30 步在局部盒内采样 180 个节点，碰撞检查基于机载危险/地形，路径简化后纯追踪。
- **MPC**：8 步时域、48 个样本、2 次 CEM 迭代，每 2 步重规划，代价含终端距离、危险、地形、能量与控制变化。
- **普通 PPO**：与 HAC-PPO 相同的观测与网络，但无代价约束、无安全层、无平滑项；保留所有方法共享的平台级速率限制/包线/终端恢复，以隔离算法差异。**APF/DWA/A*/RRT*/MPC 在 R1 起也经过完全相同的平台层**，不再绕过包线、速率限制与终端恢复。
- **PPO + 同一安全层**：普通 PPO（无 Lagrange、无 CVaR、无预测器、无域随机化、无平滑项）加上与 HAC-PPO 完全相同的一步安全投影层，使用同样的观测、网络、训练预算与平台层。它用于回答“HAC 的增益是否只是安全投影带来的”。
- **PPO + 同一安全层 + 同一预测器**：在上一基线基础上加入与 HAC 完全相同的 5 帧历史输入、108 维预测输出、同一 GRU 结构与同一监督预训练/冻结流程，但无 Lagrange、CVaR、域随机化和平滑项。它与 HAC-PPO 的差异才隔离出“算法本身”的作用（10 seeds）。

所有基线使用与 RL 相同的带噪声、带延迟前向扫描、动作延迟、动力学与评价指标；参数在 5 个验证场景上做了小范围整定。

## 8. 实验设置

- 训练分布：随机云团 4–8 个，LWC 中位数 1.25 g/m³，风 8.5 m/s，切变指数 0.10–0.25，阵风 1–4 m/s，EDR 中位 0.12。HAC-PPO 家族训练时叠加 6.6 节的域随机化。
- OOD：高 LWC（中位 1.75，7–11 胞）、强风（11.5 m/s，切变 0.20–0.35，阵风 3–7 m/s）、组合分布；OOD 评估不做域随机化。
- 训练：主方法（HAC-PPO、PPO、PPO+shield、PPO+shield+forecast）10 个种子（101–1010），消融 5 个种子，每变体约 80 k（79,872）环境步，8 并行环境，PPO 4 epochs，minibatch 1024，γ=0.99，GAE=0.95；预测器先做 600 步随机回放采集、300 次监督更新，然后冻结。
- 评价：主对比 10 seeds × 10 episodes（策略种子 101–1010）；消融 5×10（101–505）；泛化 5×8、鲁棒性 5×4、实时性 5×1 均使用策略种子 101–505。**场景种子按 split 使用互不相交的偏移**：test_id 0、val 555、OOD 111/222/333、robustness 444、realtime 777，因此验证/测试/OOD/鲁棒/实时场景不会重合。**所有方法使用同一 `scenario_seed_for(seed, episode, split)` 生成场景与初始条件（common random numbers）**。OOD/鲁棒性/实时性复用已训练检查点的策略种子 101–505，但通过上述 split 偏移使场景流与主测试（101–1010, offset 0）及验证流（offset 555）严格不相交；不再另行引入未训练的种子段。每项指标报告“种子均值”的均值±标准差，并做配对 Wilcoxon 符号秩检验 + Holm 校正（主对比 n=10，消融/泛化/鲁棒性 n=5；检验力有限，报告中同时给出逐回合数据与效应量）。
- 统计显著性标记：* p<0.05，** p<0.01，*** p<0.001，ns 不显著。

## 9. 实验结果

### 9.1 训练收敛

![训练收敛](outputs/figures/fig_training_convergence.png)

图 `fig_training_convergence` 给出 HAC-PPO、PPO、PPO+shield 与三个消融变体的成功率、侵入率、最小净距与原始回报随环境步的变化（5–10 seeds，阴影为 95% CI）。下表是**训练期快速评估点**（每变体 3 个种子 × 1 回合，仅用于观察收敛，不等同于正式评估）：

- HAC-PPO (ours): success=0.900, intrusion=0.056
- w/o CVaR: success=0.880, intrusion=0.045
- w/o domain rand.: success=0.900, intrusion=0.077
- w/o Lagrangian: success=0.900, intrusion=0.060
- w/o forecast: success=0.900, intrusion=0.083
- w/o safety layer: success=0.780, intrusion=0.064
- w/o smoothness: success=0.900, intrusion=0.049
- w/o weather encoder: success=0.900, intrusion=0.072
- PPO: success=0.910, intrusion=0.088
- PPO + same shield: success=0.950, intrusion=0.073
- PPO + shield + forecast: success=0.900, intrusion=0.066
- HAC-PPO-small: success=0.900, intrusion=0.075

注意：正式主对比见 9.2 的 10 seeds × 10 episodes，训练期快速评估因回合数少、种子不同而数值偏低，不能与本表混用。

### 9.2 主对比

| 方法 | 任务成功率 | 安全成功率 | 危险区侵入率 | CVaR₀.₉ 危险 | CVaR₀.₉ 净距 (km) | 最差 5% 净距 (km) | 最小净距 (km) | 航程 (km) | 能耗 (Wh) | RMS jerk (m/s³) | 修正次数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HAC-PPO (ours) | 0.910 ± 0.120 | 0.800 ± 0.115 | 0.035 ± 0.028 | 0.336 ± 0.134 | 0.448 ± 0.223 | 0.406 ± 0.220 | 0.376 ± 0.215 | 17.31 ± 1.66 | 81.2 ± 11.1 | 1.389 ± 0.049 | 58.7 ± 9.8 |
| PPO | 0.880 ± 0.114 (ns) | 0.830 ± 0.125 (ns) | 0.027 ± 0.014 (ns) | 0.319 ± 0.054 (ns) | 0.626 ± 0.126 (ns) | 0.586 ± 0.133 (ns) | 0.553 ± 0.138 (ns) | 18.73 ± 0.90 | 90.3 ± 4.7 | 1.347 ± 0.051 (ns) | 31.9 ± 10.7 (*) |
| PPO + same shield | 0.900 ± 0.125 (ns) | 0.840 ± 0.126 (ns) | 0.024 ± 0.012 (ns) | 0.307 ± 0.053 (ns) | 0.604 ± 0.137 (ns) | 0.564 ± 0.143 (ns) | 0.536 ± 0.147 (ns) | 18.46 ± 1.19 | 88.5 ± 7.2 | 1.356 ± 0.052 (ns) | 44.4 ± 8.9 (*) |
| PPO + shield + forecast | 0.880 ± 0.092 (ns) | 0.800 ± 0.082 (ns) | 0.026 ± 0.015 (ns) | 0.288 ± 0.057 (ns) | 0.642 ± 0.154 (ns) | 0.597 ± 0.157 (ns) | 0.561 ± 0.157 (ns) | 18.95 ± 1.17 | 91.8 ± 3.8 | 1.396 ± 0.042 (ns) | 44.6 ± 8.8 (*) |
| APF | 0.980 ± 0.042 (ns) | 0.760 ± 0.143 (ns) | 0.066 ± 0.026 (ns) | 0.462 ± 0.079 (ns) | 0.230 ± 0.073 (ns) | 0.188 ± 0.079 (ns) | 0.166 ± 0.080 (ns) | 15.85 ± 0.45 | 75.8 ± 4.1 | 1.451 ± 0.054 (ns) | 40.9 ± 4.5 (*) |
| DWA/VO | 0.940 ± 0.070 (ns) | 0.760 ± 0.151 (ns) | 0.044 ± 0.029 (ns) | 0.382 ± 0.107 (ns) | 0.307 ± 0.141 (ns) | 0.257 ± 0.144 (ns) | 0.230 ± 0.145 (ns) | 17.04 ± 0.46 | 81.4 ± 5.5 | 1.095 ± 0.043 (*) | 9.2 ± 1.6 (*) |
| A* | 0.960 ± 0.052 (ns) | 0.800 ± 0.125 (ns) | 0.044 ± 0.020 (ns) | 0.353 ± 0.051 (ns) | 0.389 ± 0.091 (ns) | 0.344 ± 0.096 (ns) | 0.313 ± 0.098 (ns) | 17.06 ± 0.52 | 89.4 ± 4.7 | 1.795 ± 0.072 (*) | 47.4 ± 4.4 (*) |
| RRT* | 0.970 ± 0.048 (ns) | 0.850 ± 0.118 (ns) | 0.037 ± 0.020 (ns) | 0.369 ± 0.055 (ns) | 0.336 ± 0.093 (ns) | 0.300 ± 0.096 (ns) | 0.279 ± 0.095 (ns) | 16.21 ± 0.45 | 83.3 ± 4.3 | 1.681 ± 0.031 (*) | 45.3 ± 4.0 (*) |
| MPC | 0.970 ± 0.048 (ns) | 0.750 ± 0.127 (ns) | 0.069 ± 0.022 (ns) | 0.478 ± 0.062 (ns) | 0.194 ± 0.078 (ns) | 0.147 ± 0.084 (ns) | 0.124 ± 0.088 (ns) | 16.01 ± 0.44 | 74.5 ± 3.6 | 1.174 ± 0.049 (*) | 12.1 ± 1.0 (*) |


表中括号为相对 HAC-PPO 的 Holm 校正配对 Wilcoxon 检验结果（同一场景/初始条件配对）。核心对照是 **PPO + 同一安全层** 与 **PPO + 同一安全层 + 同一预测器**（后者与 HAC 同观测、同 108 维预测输入、同预训练流程）：HAC-PPO 为 0.910/0.035/0.336/0.406 km（成功率/侵入率/CVaR 危险/最差 5% 净距），PPO+shield 为 0.900/0.024/0.307/0.564 km，PPO+shield+forecast 为 0.880/0.026/0.288/0.597 km。Holm 家族现为全部 9 个方法（8 个非参考比较）；对 PPO+shield 的 p 值为 success 1.0000、intrusion 1.0000、CVaR 1.0000、worst-5% 0.5039；对 PPO+shield+forecast 为 success 1.0000、intrusion 1.0000、CVaR 1.0000、worst-5% 0.5039。普通 PPO 为 0.880/0.027/0.319/0.586 km（对 HAC 的 p：success 1.0000，intrusion 1.0000）。**判读（α=0.05，Holm 家族=8）：相对 PPO+安全层，成功率差异不显著、侵入率差异不显著、CVaR 差异不显著、最差 5% 净距差异不显著；相对 **PPO+安全层+预测器**（隔离算法本身的主对照），成功率差异不显著、侵入率差异不显著、CVaR 差异不显著、最差 5% 净距差异不显著。因此，本轮不能宣称 HAC 的算法机制显著优于安全投影或“安全投影+预测器”；若点估计更优，只能作为方向性证据保留。** 相对 MPC：侵入率不显著、CVaR 不显著、最差 5% 净距不显著；相对 RRT*：侵入率不显著、最差 5% 净距不显著。 与规划器相比，RRT*/MPC 成功率 0.970/0.970，但最小净距仅 0.279/0.124 km，MPC 侵入率 0.069（对 HAC 的净距 p=0.2188，侵入率 p=0.0781）。**汇总：在 5 个安全相关指标 × 8 个非参考方法的 40 个比较中，Holm 校正（家族=8）后仅 0/40 个达到 p<0.05，最小 p=0.078；即修正家族后，没有一项**安全指标**的方法对比在 α=0.05 下显著；jerk 与修正次数仍有部分显著差异（见表中括号）。** HAC 的能耗 81.2 Wh、jerk 与修正次数并非全面占优；完整数据见表与 `outputs/raw/main_eval.csv`。**结论按配对检验如实保留：CVaR/预测器/域随机化是否带来可测增益，见 9.3 的消融。** 说明：`window_ok` 与 `success` 定义一致；到达时间只对成功回合统计。完整 LaTeX 表见 `outputs/tables/table_main.tex`，图见 `outputs/figures/fig_main_comparison.pdf` 与 `fig_pareto.pdf`。

### 9.3 消融

| 方法 | 任务成功率 | 安全成功率 | 危险区侵入率 | CVaR₀.₉ 危险 | CVaR₀.₉ 净距 (km) | 最差 5% 净距 (km) | 最小净距 (km) | 能耗 (Wh) | RMS jerk (m/s³) | 修正次数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HAC-PPO (ours) | 0.940 ± 0.055 | 0.840 ± 0.055 | 0.033 ± 0.016 | 0.347 ± 0.053 | 0.466 ± 0.171 | 0.428 ± 0.162 | 0.402 ± 0.153 | 78.4 ± 11.8 | 1.400 ± 0.039 | 61.4 ± 12.0 |
| w/o safety layer | 0.800 ± 0.235 (ns) | 0.760 ± 0.230 (ns) | 0.036 ± 0.023 (ns) | 0.321 ± 0.080 (ns) | 0.621 ± 0.208 (ns) | 0.587 ± 0.211 (ns) | 0.566 ± 0.210 (ns) | 83.5 ± 10.4 | 1.320 ± 0.064 (ns) | 30.2 ± 10.6 (ns) |
| w/o smoothness | 0.920 ± 0.045 (ns) | 0.860 ± 0.055 (ns) | 0.023 ± 0.018 (ns) | 0.265 ± 0.066 (ns) | 0.616 ± 0.151 (ns) | 0.581 ± 0.151 (ns) | 0.552 ± 0.147 (ns) | 82.8 ± 9.2 | 1.395 ± 0.050 (ns) | 56.5 ± 12.9 (ns) |
| w/o weather encoder | 0.880 ± 0.045 (ns) | 0.840 ± 0.055 (ns) | 0.016 ± 0.012 (ns) | 0.276 ± 0.063 (ns) | 0.680 ± 0.160 (ns) | 0.640 ± 0.169 (ns) | 0.612 ± 0.169 (ns) | 88.7 ± 8.2 | 1.387 ± 0.055 (ns) | 50.9 ± 8.6 (ns) |
| w/o Lagrangian | 0.900 ± 0.071 (ns) | 0.860 ± 0.089 (ns) | 0.020 ± 0.013 (ns) | 0.297 ± 0.043 (ns) | 0.630 ± 0.149 (ns) | 0.598 ± 0.151 (ns) | 0.573 ± 0.149 (ns) | 84.2 ± 8.2 | 1.374 ± 0.020 (ns) | 54.3 ± 7.8 (ns) |
| HAC-PPO-small | 0.880 ± 0.045 (ns) | 0.820 ± 0.045 (ns) | 0.026 ± 0.017 (ns) | 0.290 ± 0.028 (ns) | 0.645 ± 0.081 (ns) | 0.603 ± 0.080 (ns) | 0.575 ± 0.080 (ns) | 87.4 ± 7.7 | 1.362 ± 0.048 (ns) | 51.7 ± 9.4 (ns) |
| w/o CVaR | 0.860 ± 0.055 (ns) | 0.780 ± 0.084 (ns) | 0.028 ± 0.022 (ns) | 0.316 ± 0.095 (ns) | 0.563 ± 0.241 (ns) | 0.523 ± 0.243 (ns) | 0.496 ± 0.238 (ns) | 81.8 ± 8.1 | 1.347 ± 0.041 (ns) | 57.6 ± 13.1 (ns) |
| w/o forecast | 0.940 ± 0.055 (ns) | 0.900 ± 0.071 (ns) | 0.018 ± 0.016 (ns) | 0.283 ± 0.049 (ns) | 0.631 ± 0.124 (ns) | 0.589 ± 0.127 (ns) | 0.559 ± 0.131 (ns) | 86.2 ± 7.3 | 1.362 ± 0.070 (ns) | 50.6 ± 7.0 (ns) |
| w/o domain rand. | 0.900 ± 0.071 (ns) | 0.840 ± 0.055 (ns) | 0.033 ± 0.013 (ns) | 0.288 ± 0.055 (ns) | 0.605 ± 0.202 (ns) | 0.569 ± 0.203 (ns) | 0.545 ± 0.203 (ns) | 85.3 ± 6.6 | 1.347 ± 0.030 (ns) | 49.5 ± 7.0 (ns) |


消融（5 seeds × 10 episodes）逐项分离各机制。完整模型为 0.940/0.033/0.347/0.428 km（成功率/侵入率/CVaR/最差 5% 净距）。**安全层**：去掉后 0.800/0.036/0.321/0.587 km。**CVaR 尾部 shaping**：`no_cvar` 为 0.860/0.028/0.316/0.523 km，用于判断尾部 shaping 是否降低了最差 10% 暴露（CMDP 代价本身始终是二值侵入事件）。**预测器**：`no_predictor` 为 0.940/0.018/0.283/0.589 km。**域随机化**：`no_dr` 为 0.900/0.033/0.288/0.569 km。其他消融：无 Lagrange 0.900/0.020，无气象编码器 0.880/0.016，无平滑 0.920/0.023，small 0.880/0.026。**判读（5 seeds，Holm 校正，α=0.05）：`no_cvar` 的侵入率差异不显著、CVaR 差异不显著；`no_predictor` 的侵入率差异不显著、CVaR 差异不显著；`no_dr` 的侵入率差异不显著、CVaR 差异不显著。在 32 个变体-指标比较中，Holm 校正后最小 p=0.500，0 项达到 0.05。** 未达显著的模块一律表述为“本规模下未产生可测收益/仅有方向性证据”，不宣称有效；也不因消融方向不利而修改评价口径。

### 9.4 跨场景泛化

| 分布 | 方法 | n | 成功率 | 侵入率 | CVaR₀.₉ | 最小净距 (km) |
|---|---|---:|---:|---:|---:|---:|
| 高 LWC | HAC-PPO (ours) | 5 | 0.775 ± 0.137 | 0.099 ± 0.034 | 0.543 ± 0.121 | 0.175 ± 0.118 |
| 高 LWC | PPO | 5 | 0.875 ± 0.088 | 0.090 ± 0.015 | 0.501 ± 0.035 | 0.248 ± 0.116 |
| 高 LWC | PPO + same shield | 5 | 0.875 ± 0.088 | 0.075 ± 0.014 | 0.468 ± 0.038 | 0.270 ± 0.127 |
| 高 LWC | PPO + shield + forecast | 5 | 0.825 ± 0.112 | 0.065 ± 0.018 | 0.446 ± 0.039 | 0.306 ± 0.120 |
| 高 LWC | MPC | 5 | 0.975 ± 0.056 | 0.186 ± 0.051 | 0.734 ± 0.102 | -0.004 ± 0.068 |
| 高 LWC | A* | 5 | 0.975 ± 0.056 | 0.135 ± 0.059 | 0.663 ± 0.113 | 0.069 ± 0.051 |
| 高 LWC | RRT* | 5 | 0.950 ± 0.068 | 0.115 ± 0.023 | 0.611 ± 0.064 | 0.050 ± 0.051 |
| 强风 | HAC-PPO (ours) | 5 | 0.775 ± 0.163 | 0.038 ± 0.024 | 0.332 ± 0.085 | 0.324 ± 0.250 |
| 强风 | PPO | 5 | 0.850 ± 0.105 | 0.054 ± 0.035 | 0.353 ± 0.100 | 0.419 ± 0.067 |
| 强风 | PPO + same shield | 5 | 0.850 ± 0.137 | 0.032 ± 0.024 | 0.294 ± 0.061 | 0.450 ± 0.138 |
| 强风 | PPO + shield + forecast | 5 | 0.775 ± 0.163 | 0.023 ± 0.022 | 0.267 ± 0.072 | 0.500 ± 0.137 |
| 强风 | MPC | 5 | 0.950 ± 0.112 | 0.088 ± 0.036 | 0.544 ± 0.107 | 0.049 ± 0.095 |
| 强风 | A* | 5 | 0.900 ± 0.163 | 0.049 ± 0.028 | 0.340 ± 0.042 | 0.272 ± 0.145 |
| 强风 | RRT* | 5 | 0.975 ± 0.056 | 0.036 ± 0.025 | 0.406 ± 0.077 | 0.191 ± 0.161 |
| 组合 | HAC-PPO (ours) | 5 | 0.800 ± 0.143 | 0.098 ± 0.047 | 0.511 ± 0.080 | 0.293 ± 0.124 |
| 组合 | PPO | 5 | 0.875 ± 0.088 | 0.096 ± 0.025 | 0.510 ± 0.052 | 0.316 ± 0.085 |
| 组合 | PPO + same shield | 5 | 0.900 ± 0.105 | 0.075 ± 0.015 | 0.473 ± 0.041 | 0.380 ± 0.039 |
| 组合 | PPO + shield + forecast | 5 | 0.750 ± 0.177 | 0.079 ± 0.028 | 0.470 ± 0.037 | 0.392 ± 0.085 |
| 组合 | MPC | 5 | 0.925 ± 0.112 | 0.227 ± 0.051 | 0.777 ± 0.117 | -0.004 ± 0.123 |
| 组合 | A* | 5 | 0.900 ± 0.105 | 0.137 ± 0.038 | 0.594 ± 0.048 | 0.178 ± 0.032 |
| 组合 | RRT* | 5 | 0.925 ± 0.112 | 0.130 ± 0.038 | 0.622 ± 0.081 | 0.166 ± 0.066 |
| **OOD 合并** | HAC-PPO (ours) | 5 | 0.783 ± 0.108 | 0.079 ± 0.020 | 0.462 ± 0.072 | 0.264 ± 0.150 |
| **OOD 合并** | PPO | 5 | 0.867 ± 0.062 | 0.080 ± 0.021 | 0.455 ± 0.050 | 0.328 ± 0.052 |
| **OOD 合并** | PPO + same shield | 5 | 0.875 ± 0.059 | 0.061 ± 0.013 | 0.412 ± 0.029 | 0.367 ± 0.067 |
| **OOD 合并** | PPO + shield + forecast | 5 | 0.783 ± 0.116 | 0.056 ± 0.018 | 0.394 ± 0.046 | 0.399 ± 0.062 |
| **OOD 合并** | MPC | 5 | 0.950 ± 0.068 | 0.167 ± 0.011 | 0.685 ± 0.028 | 0.014 ± 0.062 |
| **OOD 合并** | A* | 5 | 0.925 ± 0.085 | 0.107 ± 0.020 | 0.533 ± 0.049 | 0.173 ± 0.045 |
| **OOD 合并** | RRT* | 5 | 0.950 ± 0.054 | 0.094 ± 0.013 | 0.546 ± 0.027 | 0.136 ± 0.074 |


注：表中为种子均值 ± 标准差，n 为种子数（每个 split 每种子 8 回合）；“OOD 合并”先对三种分布按种子取均值，再跨种子统计。正文数字与上表逐项一致。

分分布看：高 LWC 下 HAC-PPO 为 0.775/0.099，普通 PPO 为 0.875/0.090，PPO+shield 为 0.875/0.075；强风下 HAC-PPO 为 0.775/0.038，PPO 为 0.850/0.054，PPO+shield 为 0.850/0.032；组合分布下 HAC-PPO 为 0.800/0.098，PPO 为 0.875/0.096，PPO+shield 为 0.900/0.075。**第三轮的主要目标之一是压低 v2 的 OOD 侵入率（高 LWC 8.8%、组合 8.3%）；本轮 HAC 的对应值为 0.099 与 0.098，与 v2 基本持平（组合甚至更高），说明域随机化没有解决 OOD 8–9% 侵入率问题；该目标本轮未达成。** 同时 HAC 的 OOD 成功率（0.775/0.800）低于 PPO+shield（0.875/0.900），且侵入率更高，呈现“任务完成更差、危险暴露更高”的 OOD 行为。按 split 的完整数值见 `outputs/raw/generalization_eval.csv` 与 `table_generalization.tex`。

### 9.5 传感器噪声、风扰与推理延迟鲁棒性

![鲁棒性](outputs/figures/fig_robustness.png)

按轴、水平的成功率/侵入率完整表见 `outputs/tables/table_robustness.tex` 与 `outputs/raw/robustness_eval.csv`（每水平 5 seeds × 4 回合，不作显著性宣称）。

- **传感器噪声 0→2×**：HAC-PPO 成功率 0.800→0.800（各水平最高 0.850），侵入率 0.027→0.037；普通 PPO 成功率恒为 0.950，PPO+shield 为 0.850→0.950。HAC 在该轴上的成功率低于两个 PPO 变体。
- **风/阵风 0.5→2×**：HAC-PPO 成功率 0.950→0.550，PPO 为 1.000→0.500，PPO+shield 为 1.000→0.500，MPC 为 1.000→0.700。2× 风下 HAC 侵入率 0.052、PPO 0.045、PPO+shield 0.045；HAC 与 PPO 相当或略高，**未表现出更低危险暴露**。MPC 在 2× 风下成功率最高，但侵入率 0.077，约为 HAC 的 1.5 倍。
- **注入推理延迟 0→200 ms**：HAC-PPO 成功率 0.850→0.800，侵入率 0.035→0.038；PPO 成功率恒为 0.950。**需要说明：控制周期 $\Delta t=1$ s 时，50/100/200 ms 均量化为同一 1 步动作延迟，因此三个水平的数值完全相同；该轴实际只区分“无注入延迟”与“1 步延迟”，不能解读为随延迟单调退化。**

总体上，R1 的鲁棒性扫描没有显示 HAC 优于 PPO/PPO+安全层的证据：其成功率普遍低 0.05–0.15，危险暴露与 PPO 相当；MPC 成功率最高，但危险暴露显著更高。该判读与主对比及 R1 统计校正后的结论一致。

### 9.6 实时性与边缘部署

![实时性](outputs/figures/fig_realtime.png)

5/10/20 Hz 与 0/100/200 ms 注入延迟下的成功率/侵入率见 `outputs/tables/table_realtime.tex`。HAC-PPO 的平均成功率为 0.800，侵入率在 0.055–0.069 之间；普通 PPO 的成功率为 0.800，侵入率 0.063–0.071，PPO+shield 的成功率为 0.911，侵入率 0.018–0.038。三者在 5/10/20 Hz 与 0–200 ms 延迟下均保持可用，实时性本身不构成 HAC 的显著优势来源；**在该压力测试中 HAC 的侵入率与普通 PPO 相当，且明显高于 PPO+shield，HAC 未表现出安全优势。**实时因子 $\mathrm{RTF}=\Delta t/T_{infer}$：20 Hz 时 $\Delta t=50$ ms，策略 FP32 单次推理 0.204 ms，加上预测器 0.151 ms 后总计 0.319 ms；即使按 3× 边缘折算（0.96 ms），RTF≈52，仍有充足裕度。当 RTF<1 时策略无法在控制周期内完成推理，实际动作延迟增加，性能下降。

### 9.7 推理时延、参数量与量化

- HAC-PPO FP32: 0.204 ms (p95 0.218 ms), 参数量 127160, MACs 276288。
- HAC-PPO INT8: 0.308 ms (p95 0.402 ms), 参数量 127160, MACs 276288。
- HAC-PPO small: 0.121 ms (p95 0.140 ms), 参数量 25208, MACs 174720。
- Hazard predictor (GRU): 0.151 ms (p95 0.172 ms), 参数量 38764, MACs 106080。
- HAC-PPO total (forecast + policy): 0.319 ms (p95 0.451 ms), 参数量 165924, MACs 382368。


![时延](outputs/figures/fig_latency.png)

INT8 动态量化只量化 Linear 层，CNN 与 Norm 保持 FP32。在 host CPU 单线程上，策略 FP32 为 0.204 ms，INT8 动态量化后为 0.308 ms，反而慢于 FP32——对该约 0.13 M 参数的小模型，动态量化的转换/调度开销超过了算术收益。GRU 预测器单独为 0.151 ms（38.8 k 参数、0.11 M MACs），预测器+策略总计 0.319 ms；hidden=64 的 small 变体为 0.121 ms。即使计入预测器，20 Hz 的 50 ms 周期仍有约两个数量级裕度（host CPU 单线程）。闭环 25 回合的成功率：FP32 0.880、INT8 0.880、small 0.840、PPO 0.880（对应侵入率 0.055/0.058/0.045/0.037），见 `outputs/raw/edge_closed_loop_*.csv`。量化与轻量模型都能在推理预算内运行，但闭环指标上没有出现 HAC 优于 PPO 的证据。**再次强调：以上均为 host CPU 实测；3× 边缘列是估算。**

### 9.8 轨迹示例

![场景与轨迹](outputs/figures/fig_scenario_trajectories.png)

图 `fig_scenario_trajectories` 展示同一测试场景下 HAC-PPO、PPO、MPC、A* 的平面轨迹与高度剖面；背景为 z=2 km 的危险严重度等值填色与地形等高线。

## 10. 可直接写入论文的英文素材

### 10.1 Abstract draft

> This paper addresses online local trajectory correction for weather-modification unmanned aerial vehicles (UAVs) that must transit hazardous airspace containing high liquid-water-content (LWC) clouds, wind shear and gusts, high-temperature turbulence, and icing zones. We develop a reproducible three-dimensional, partially observable simulation platform that couples procedurally generated atmospheric fields, a reduced-order fixed/composite-wing UAV with icing and high-temperature performance degradation, forward-looking radar/lidar sensing with noise and delay, and an onboard edge-computing loop. The proposed Hazard-Aware Constrained Proximal Policy Optimization (HAC-PPO) augments PPO with (i) a cost-critic Lagrangian, (ii) a reward-side CVaR$_{0.9}$ tail shaping term that penalises the worst decile of per-step hazard severity, while the cost channel counts binary intrusions at $h>0.5$, (iii) a frozen lightweight GRU predictor of the next forward-sensor hazard rings, (iv) a one-step safety projection layer, (v) a smoothness regulariser with command-rate limiting, and (vi) a lightweight weather encoder. Training additionally randomises cloud morphology, LWC/EDR, shear/gust and sensor noise. Unlike ordinary PPO, hazard exposure is a separate constrained cost rather than a fixed reward penalty. To separate algorithmic gains from the safety projection and the predictor, we add two PPO baselines: one equipped with the identical safety layer, and one equipped with both the identical safety layer and the identical 108-D hazard forecast (same history input and pre-training). Across ten paired seeds and ten held-out episodes per seed (common random numbers), HAC-PPO achieves a success rate of 0.910, a hazard-intrusion rate of 0.035, a CVaR$_{0.9}$ hazard of 0.336, and a worst-5% clearance of 0.406 km. PPO with the same shield reaches 0.900/0.024/0.307/0.564 km, and PPO with the same shield and forecast reaches 0.880/0.026/0.288/0.597 km. With the Holm family set to all nine methods, the corrected p-values against PPO+shield+forecast are p=1.000 (success), p=1.000 (intrusion), and p=1.000 (CVaR). Across five safety metrics and eight non-reference methods (40 comparisons), 0 of 40 survive at p<0.05 (minimum p=0.078); every safety difference against PPO with the identical shield is non-significant. We report these outcomes without changing the protocol or selecting seeds: differences that are not significant are stated as directional only. Sampling planners RRT* and MPC reach 0.970/0.970 success but with much smaller minimum clearance (0.279/0.124 km) and, for MPC, higher intrusion (0.069). The ablation separates the contributions of CVaR, the predictor, domain randomisation, the safety layer, the Lagrangian and the weather encoder, and reports negative results explicitly.

### 10.2 Method paragraph

> HAC-PPO solves a constrained Markov decision process in which the reward encodes mission progress, energy, smoothness, and a CVaR$_{0.9}$ tail-shaping term on hazard severity, while a separate cost channel counts binary hazard intrusions ($h>0.5$). A cost critic and generalized advantage estimation provide cost advantages, and an adaptive Lagrange multiplier is updated by dual ascent so that the per-step intrusion probability approaches the budget $d=0.015$; in practice the multiplier saturates at its cap of 2.0 on most seeds (mean final $\bar\lambda=1.954$, mean final training cost 0.094), so the constraint is reported empirically rather than asserted. At execution time, a safety projection layer evaluates a small set of candidate commands with a three-step onboard prediction; feasible commands satisfy an inflated risk threshold and a terrain-clearance margin, and the command closest to the nominal policy action is selected. All learned policies additionally share platform-level envelope protection (terrain floor and minimum commanded speed) and a terminal recovery layer that attenuates the residual near the goal, so that the comparison isolates hazard-awareness rather than low-level flyability. A smoothness term penalises changes in consecutive policy means, and a command-rate limiter bounds the executed action increment. A two-layer convolutional encoder compresses the forward sensor tensor into a 32-dimensional weather embedding, keeping the onboard inference budget below one millisecond on a single CPU thread for the full model.

### 10.3 Results paragraph

> On the paired in-distribution test set, HAC-PPO attains a success rate of 0.910, an intrusion rate of 0.035, a CVaR$_{0.9}$ hazard of 0.336 and a worst-5% clearance of 0.406 km; PPO with the identical safety layer reaches 0.900/0.024/0.307/0.564 km, and PPO with the identical safety layer and forecast reaches 0.880/0.026/0.288/0.597 km. With the Holm family covering all nine methods, the corrected p-values against PPO+shield+forecast are 1.000 (success), 1.000 (intrusion), 1.000 (CVaR) and 0.504 (worst-5% clearance); differences that do not reach 0.05 are reported as directional only. MPC and RRT* attain 0.970/0.970 success but with far smaller minimum clearance (0.124/0.279 km). In the ablation, removing the safety layer changes intrusion from 0.033 to 0.036 and CVaR from 0.347 to 0.321; removing CVaR gives 0.028/0.316, removing the predictor gives 0.018/0.283, and removing domain randomisation gives 0.033/0.288 (intrusion/CVaR). Under the high-LWC and combined OOD shifts, HAC-PPO's intrusion rates remain 0.099 and 0.098 (v2: 0.088/0.083), and its OOD success (0.775/0.800) is below PPO with the same shield (0.875/0.900); domain randomisation therefore does not solve the OOD intrusion problem, and the 1.5% constraint is not met even in-distribution (3.5% observed); we report this failure explicitly. The deployed pipeline contains 127.2 k policy parameters (including the 108-D forecast input) plus 38.8 k predictor parameters (165.9 k in total); on one CPU thread the strategy takes 0.204 ms, the predictor 0.151 ms, and the combined pipeline 0.319 ms. Dynamic INT8 quantisation does not reduce latency for this small model (0.308 ms).

### 10.4 Figure/table captions

- **Fig. 1** System architecture: onboard perception–edge inference–local correction–flight control loop.
- **Fig. 2** Example hazard field at z=2 km, terrain contours, and trajectories of HAC-PPO, PPO, MPC and A*.
- **Fig. 3** Training convergence (5–10 seeds, mean and 95% CI).
- **Fig. 4** Main comparison on success, intrusion, clearance, path length, energy, and smoothness.
- **Fig. 5** Ablation and Pareto trade-offs.
- **Fig. 6** Cross-scenario generalisation.
- **Fig. 7** Robustness to sensor noise, wind/gust scaling and injected inference delay.
- **Fig. 8** Real-time stress test at 5/10/20 Hz.
- **Fig. 9** Measured onboard inference latency (host CPU, single thread).
- **Table 1** Scenario parameters and physical rationale.
- **Table 2** Metric definitions.
- **Table 3** Main comparison with significance tests.
- **Table 4** Ablation.
- **Table 5** Cross-scenario generalisation.
- **Table 6** Robustness.
- **Table 7** Real-time stress test.
- **Table 8** Inference cost and quantisation.

## 11. 局限与诚实声明

1. 没有真实机载/风洞/试飞数据；大气场与无人机模型是简化模型，结论应在真实数据上再验证。
2. 没有 Jetson 类边缘硬件；时延为 host CPU 单线程实测，3× 列为估算。
3. 主对比使用 10 个种子，消融/泛化/鲁棒性使用 5 个种子；检验力仍有限，报告同时给出逐回合原始数据与效应量，避免只依赖 p 值。
4. 安全层只对“已感知”区域做投影，未知区域按乐观假设处理；因此不能宣称硬安全保证。
5. 训练使用残差先验以提升样本效率；普通 PPO 与 PPO+安全层基线使用同一观测、平台级包线与终端恢复层，但关闭对应的算法机制，以隔离算法差异。
6. 场景参数范围参考公开文献与行业规范，但未做真实气象再分析数据的统计拟合。
7. **混合结果**：本轮新增 CVaR 尾部约束、GRU 预测器与域随机化，并加入 PPO+同一安全层的公平基线。是否带来可测增益完全以 5 种子消融与 10 种子配对检验为准；若相对 PPO+shield 仍不显著，则如实保留“算法增益未被证实”的结论，不修改评价口径、不挑选种子。安全层、Lagrange 约束、气象编码器在前两轮已呈现“部分有效、部分无效”的混合证据，同样按原口径保留。
8. 预测器只在训练分布上做监督预训练后冻结，没有在线自适应；域随机化只覆盖配置中列出的参数轴，不能保证对真实气象分布外推。
9. **非等算力对比**：HAC-PPO 含预测器共 165.9 k 参数、0.31 ms/步，而 PPO+shield 为 99.5 k、约 0.17 ms/步。虽然两者差距仍远低于 50 ms 边缘预算，但严格意义上不是等参数/等算力对比；若把 HAC 裁剪到与基线同算力，算法增益可能更小。
10. **CMDP 约束未满足**：HAC-PPO 的 Lagrange 乘子在 10 个主方法种子中多数达到上限 2.0（平均 $\bar\lambda=1.954$），训练末期平均代价约 0.094，远高于 $d=0.015$；部署侵入率为 0.035，同样高于 1.5%。因此本文只能报告“经验侵入率”，不能宣称约束在训练或部署分布上被满足；这也说明安全投影/尾部 shaping 并未把侵入压到目标预算。
11. **延迟轴分辨率不足**：控制周期 $\Delta t=1$ s 时，注入 50/100/200 ms 均量化为同一 1 步动作延迟，鲁棒性实验的三个延迟水平数值相同；该轴只区分“无注入”与“1 步延迟”，不能用于宣称随延迟单调的性能退化。真正的高频压力测试见 5/10/20 Hz 实时性实验。
12. **统计功效**：R1 校正后，主对比 40 个方法-指标比较中仅 0 个达到 p<0.05（最小 p=0.078），消融 32 个比较中 0 个显著（最小 p=0.500）。这说明在本样本量下无法把多数差异与噪声区分开；本文不把“不显著”解释为“等价”，也不据此宣称算法优越。

## 12. 图表与数据清单

- 原始逐回合数据：`outputs/raw/main_eval.csv`, `ablation_eval.csv`, `generalization_eval.csv`, `robustness_eval.csv`, `realtime_eval.csv`, `edge_latency.csv`, `edge_closed_loop_*.csv`, `train_summary.csv`, `training_eval_all.csv`。
- 图：`outputs/figures/*.pdf` 与 `*.png`（300 dpi）。
- 表：`outputs/tables/*.tex`。
- 第一版归档（用于第 13 节对比）：`outputs/v1/raw/`、`outputs/v1/tables/`、`outputs/v1/figures/`、`outputs/v1/results_report_v1.md`。
- 第二轮归档（用于第 14 节对比）：`outputs/v2/raw/`、`outputs/v2/tables/`、`outputs/v2/figures/`、`outputs/v2/checkpoints/`、`outputs/v2/results_report_v2.md`。
- 复现：`python run_all.py --profile standard`（80k 步；见 README）。

## 13. 第二轮迭代：相对第一版的改动与结果对比

本轮针对第一版“HAC 0.620、PPO 0.080、时间窗边缘大量失败”的问题做了以下改动：

1. **平台级可飞性（对所有学习策略一致开启）**：地形包线（净空 <0.45 km 强制爬升）、指令速率限制 0.50、速度下限 0.70（目标空速约 28.5 m/s）。
2. **终端恢复层**：距目标 4 km 且进入作业窗前后，将残差衰减到 0.10，由标称纯追踪接管，解决“晚到 1–5 秒”与末端盘旋。
3. **课程学习**：训练前 60% 将航线危险胞缩放到 35%–100%、LWC/EDR 中位数缩放到 65%–100%。
4. **奖励塑形**：新增目标势函数进度、前向近距危险（前瞻）惩罚与几何净空软屏障；危险惩罚 2.0→3.0。
5. **约束稳定化**：cost limit 0.020→0.015，Lagrange 步长 0.40→0.25，乘子上限设为 2.0（第一版 120k 时乘子升到 4.18 导致策略崩溃）。
6. **更强的安全投影**：危险膨胀 1.8、风险阈值 0.20、预测时域 3 步。
7. **主对比扩到 10 个种子**；PPO 也在同一平台层下重训，避免“93% 撞地”的稻草人基线。

| 指标（种子均值） | v1 HAC (5 seeds) | v2 HAC (10 seeds) | v3 HAC (10 seeds) | v1 PPO (5 seeds) | v2 PPO (10 seeds) | v3 PPO (10 seeds) |
|---|---|---|---|---|---|---|
| 成功率 | 0.620 | 0.930 | 0.910 | 0.080 | 0.880 | 0.880 |
| 侵入率 | 0.029 | 0.024 | 0.035 | 0.021 | 0.027 | 0.027 |
| 最小净距 (km) | 0.484 | 0.503 | 0.376 | 1.479 | 0.553 | 0.553 |
| 能耗 (Wh) | 67.3 | 86.3 | 81.2 | 18.0 | 90.3 | 90.3 |
| jerk | 1.196 | 1.390 | 1.389 | 0.932 | 1.347 | 1.347 |
| 修正次数 | 52.2 | 55.8 | 58.7 | 6.0 | 31.9 | 31.9 |

注：v1 PPO 的净距来自其未完成任务的短航程，不能解读为更安全；v2 修复可飞性后才具备可比性。v3 的改动（CVaR、预测器、域随机化、PPO+shield）见第 14 节。

**对比解读**：从 v1 到 v2，HAC 的成功率 0.620→0.930，侵入率 0.029→0.024；v2→v3 的变化为成功率 0.930→0.910、侵入率 0.024→0.035。第一版 PPO 是稻草人，v2 修复平台可飞性后才具可比性；v3 进一步用 PPO+同一安全层做算法对算法比较。**任何提升都应结合第 14 节的配对检验与消融判断，不能把 v1→v2 的平台修复收益算作受限/安全 RL 的贡献。**

## 14. 第三轮迭代：算法对算法比较与 v2 逐项对比

本轮针对“必须做成算法对算法的可信比较”做了七项改动：

1. **CVaR 尾部 shaping**：CMDP 代价改为二值侵入事件（阈值 0.5，$d=0.015$ 即 1.5% 侵入率）；CVaR 作为奖励侧 worst-10% 危险均值惩罚（α=0.9，coef 0.5，budget 0.50），并报告 episode 级 CVaR 危险、CVaR 净距与最差 5% 净距；`no_cvar` 消融关闭尾部 shaping。
2. **机载危险场预测器**：5 帧 GRU（38.8 k 参数、0.11 M MACs）预测下一帧 4 个距离环危险度，监督预训练后冻结；`no_predictor` 消融移除。
3. **域随机化**：训练时随机化云胞数量/半径、LWC/EDR、切变/阵风与传感器噪声（0.5–2×）；`no_dr` 消融关闭。评估分布与种子不变。
4. **PPO + 同一安全层（+ 同一预测器）**：新增 `ppo_shield` 与修订版 `ppo_shield_pred` 基线；后者与 HAC 同观测、同 108 维预测输入、同安全层和同训练预算，用于把算法本身的增益从安全投影与预测器中分离出来。
5. **配对评估**：所有方法使用同一 `scenario_seed_for`，主方法 10 seeds×10 episodes，配对 Wilcoxon + Holm（修订 R1 起 Holm 家族为全方法族）；主指标含成功率、侵入率、最差 5% 净距、CVaR、能耗、时延。验证流使用 offset 555，OOD 111/222/333，鲁棒性 444，实时性 777，与主测试（offset 0）场景不相交。
6. **消融分离**：`no_cvar`、`no_predictor`、`no_dr` 分别隔离三项新机制（5 seeds×10 episodes）。
7. **不挑种子、不改口径**：若相对 PPO+shield 不显著，保留原结论。

| 指标（种子均值） | v2 HAC | v3 HAC | v2 PPO | v3 PPO | v3 PPO+shield |
|---|---|---|---|---|---|
| 成功率 | 0.930 | 0.910 | 0.880 | 0.880 | 0.900 |
| 侵入率 | 0.024 | 0.035 | 0.027 | 0.027 | 0.024 |
| CVaR₀.₉ 危险 | -- | 0.336 | -- | 0.319 | 0.307 |
| 最差 5% 净距 (km) | -- | 0.406 | -- | 0.586 | 0.564 |
| 最小净距 (km) | 0.503 | 0.376 | 0.553 | 0.553 | 0.536 |
| 能耗 (Wh) | 86.3 | 81.2 | 90.3 | 90.3 | 88.5 |
| OOD 高 LWC 侵入率 | 0.088 | 0.099 | -- | 0.090 | 0.075 |
| OOD 组合侵入率 | 0.083 | 0.098 | -- | 0.096 | 0.075 |

注：v2 未记录 episode 级 CVaR 与最差 5% 净距，故以 “--” 表示不可比；OOD 行为 5 seeds×8 episodes 的均值。表中全部数值来自 `outputs/raw/*.csv`，配对检验见 9.2。

**本轮结论（数据驱动）**：相对 PPO+同一安全层，成功率差异不显著、侵入率差异不显著、CVaR 差异不显著、最差 5% 净距差异不显著；消融中 `no_cvar` 的 CVaR 差异不显著、`no_predictor` 的 CVaR 差异不显著、`no_dr` 的 CVaR 差异不显著。**OOD 方面，HAC 的高 LWC/组合侵入率为 0.099/0.098，相对 v2 的 8.8%/8.3% 未改善，且 OOD 成功率低于 PPO+shield——域随机化既未解决 OOD 8–9% 侵入率问题，也未在消融中显示出可测的分布内尾部收益（`no_dr` 的 CVaR 差异不显著）。** 若某项不显著或方向不利，本报告保留该结果，不通过改口径或挑种子使其显著。第三轮的主要价值在于把“算法 vs 安全投影”的混淆拆开、把期望约束与尾部约束拆开，并给出可复跑的配对证据；是否在论文中主张算法优势，严格以上述判定为准。

## 15. Revision R1：审稿问题的逐项修复与前后对比

本轮（R1）不改变评价指标定义、不改变种子选择规则，只修复可信度问题。修复项与结果如下。

### 15.1 修复清单

1. **统计校正**：`to_latex()` 与报告中的配对检验此前只传入 `(reference, method)` 两个方法，Holm 家族大小退化为 1。R1 改为**以表中全部非参考方法为家族**（主表 k=8，消融 k=8），重新生成表 4、所有显著性标记与 p 值。
2. **基线公平性**：APF/DWA/A*/RRT*/MPC 现在与学习策略共用同一平台层（地形包线、指令速率限制、终端恢复/速度下限）；新增 **PPO + 同一安全层 + 同一危险场预测器** 基线（同观测、同 5 帧历史、同 108 维预测输出与预训练），10 seeds。
3. **数据划分**：新增验证流 offset 555，训练期周期评估改用 `val`；OOD 111/222/333、鲁棒性 444、实时性 777 各自使用独立偏移，策略种子仍为 101–1010/101–505，但与主测试（offset 0）的场景种子严格不相交。
4. **CMDP 一致性**：代价改为二值侵入事件 $c_t=\mathbf1[h>0.5]$，约束为每步平均 $d=0.015$（即 1.5% 侵入率）；CVaR 移至奖励侧作为尾部 shaping，不再与代价混用；瞬时危险惩罚是稠密 shaping，与二值约束不是同一量的重复计入。
5. **OOD 表**：改为逐分布 + 合并均值，全部给出 mean ± sd 与 n，正文数字与表一致。
6. **重新生成**：results_report.md、10 张图、9 个 LaTeX 表全部由 R1 数据重新生成。

### 15.2 主结果：R1 前后

| 指标 | HAC 前 | HAC 后 | PPO+shield 前 | PPO+shield 后 | PPO+shield+forecast 后 |
|---|---:|---:|---:|---:|---:|
| 成功率 | 0.900 | 0.910 | 0.900 | 0.900 | 0.880 |
| 侵入率 | 0.020 | 0.035 | 0.024 | 0.024 | 0.026 |
| CVaR₀.₉ 危险 | 0.290 | 0.336 | 0.307 | 0.307 | 0.288 |
| 最差 5% 净距 (km) | 0.462 | 0.406 | 0.564 | 0.564 | 0.597 |
| 能耗 (Wh) | 81.8 | 81.2 | 88.5 | 88.5 | 91.8 |

注：HAC 因 CMDP 代价定义变化而重训；PPO/PPO+shield 不使用代价通道，检查点复用，表中差异只来自评估与统计口径。PPO+shield+forecast 为 R1 新增基线，10 seeds 从头训练（同观测、同 5 帧历史、同 108 维预测输出与预训练）。主测试场景与种子未变。**变化方向需如实说明：HAC 重训后成功率 0.900→0.910，但侵入率 0.020→0.035、CVaR 0.290→0.336、最差 5% 净距 0.462→0.406 km 均变差；这是二值代价 + 域随机化重训的结果，不是评估口径变化，也不能被解读为改进。**

### 15.3 Holm 家族修复的直接后果

| 对比 | 指标 | R1 前 p（家族=1） | R1 后 p（家族=8） |
|---|---|---:|---:|
| HAC vs PPO+shield | 成功率 | 1.0000 | 1.0000 |
| HAC vs PPO+shield | 侵入率 | 0.4922 | 1.0000 |
| HAC vs PPO+shield | CVaR | 0.5566 | 1.0000 |
| HAC vs PPO+shield | 最差 5% 净距 | 0.1309 | 0.5039 |
| HAC vs PPO+shield+forecast | 侵入率 | -- | 1.0000 |
| HAC vs PPO+shield+forecast | CVaR | -- | 1.0000 |
| HAC vs MPC | 侵入率 | 0.0039 | 0.0781 |
| HAC vs MPC | CVaR | 0.0039 | 0.1562 |
| HAC vs MPC | 最差 5% 净距 | 0.0039 | 0.2188 |
| HAC vs RRT* | 成功率 | 0.0376 | 0.5301 |
| HAC vs RRT* | 侵入率 | 0.0059 | 1.0000 |
| HAC vs RRT* | CVaR | 0.0273 | 1.0000 |

**判读**：Holm 家族扩大后，每个 p 值至少乘以接近 8 的因子。**R1 前在家族=1 口径下显著的比较全部消失：HAC 相对 MPC 的侵入率/CVaR/最差 5% 净距 p=0.0039/0.0039/0.0039，R1 后变为 0.0781/0.1562/0.2188；相对 RRT* 的成功率/侵入率/CVaR p=0.0376/0.0059/0.0273，R1 后变为 0.5301/1.0000/1.0000。HAC 相对 PPO+shield 在 R1 前已不显著，R1 后仍不显著。** 本表逐项给出，正文的显著性结论全部以 R1 后 p 值为准；不因更多指标变为不显著而回退口径或调整指标。

### 15.4 规划器平台层修复（同一场景/种子）

| 方法 | 成功率（前→后） | 侵入率（前→后） | 最小净距 km（前→后） |
|---|---|---|---|
| APF | 0.640 → 0.980 | 0.066 → 0.066 | 0.222 → 0.166 |
| DWA | 0.370 → 0.940 | 0.024 → 0.044 | 0.435 → 0.230 |
| A* | 0.880 → 0.960 | 0.041 → 0.044 | 0.340 → 0.313 |
| RRT* | 0.950 → 0.970 | 0.034 → 0.037 | 0.279 → 0.279 |
| MPC | 0.950 → 0.970 | 0.066 → 0.069 | 0.098 → 0.124 |

注：规划器与学习策略现在共用包线/速率限制/终端恢复；场景与种子未变，因此该表只隔离平台层的影响。

### 15.5 数据划分与 OOD

R1 前 OOD 使用偏移 111/222/333，但训练期周期评估在 `test_id` 上做模型选择，且鲁棒性/实时性复用 test_id 场景。OOD 本身的前后场景种子相同，可直接比较：

| OOD 分布 | HAC 侵入率 前→后 | HAC 成功率 前→后 | PPO+shield+forecast 后（侵入率/成功率） |
|---|---|---|---|
| 高 LWC | 0.087 → 0.099 | 0.725 → 0.775 | 0.065 / 0.825 |
| 强风 | 0.026 → 0.038 | 0.750 → 0.775 | 0.023 / 0.775 |
| 组合 | 0.092 → 0.098 | 0.700 → 0.800 | 0.079 / 0.750 |

R1 后：周期评估改用 `val`（offset 555），鲁棒性 444、实时性 777，OOD 仍为 111/222/333；因此除主测试外，所有评估场景流都与主测试不相交。主测试（10 seeds）保持完全相同的场景种子，HAC 的差异来自 CMDP 重训而非场景变化。PPO/PPO+shield 的检查点复用，其训练期周期评估只用于收敛曲线、不参与模型选择或超参选择，因此不构成对测试集的选择偏差；R1 重训的 HAC 与 PPO+shield+forecast 则完整使用互不相交的验证流。

### 15.6 R1 总体判读（逐项）

1. **统计校正**：5 个安全指标 × 8 个非参考方法共 40 个比较中，Holm 家族=8 后仅 0/40 个达到 p<0.05（最小 p=0.078）；原先相对 MPC/RRT* 的显著优势全部消失，HAC 与 PPO+安全层仍全部不显著（jerk/修正次数的显著差异不属于安全指标）。
2. **基线公平性**：规划器共用平台层后成功率上升（APF 0.640→0.980，RRT* 0.950→0.970，MPC 0.950→0.970），侵入率也随成功率上升而未下降；新增的 PPO+shield+forecast 与 HAC 的全部安全指标差异不显著，因此不能把差异归因于算法机制。
3. **数据划分**：验证流 offset 555、OOD 111/222/333、鲁棒 444、实时 777 与主测试 offset 0 互不相交；OOD 结果仍为高 LWC 0.099、组合 0.098，远高于 $d=0.015$，且与 v2 持平。
4. **CMDP 一致性**：代价为二值侵入，$d=0.015$；CVaR 在奖励侧，避免重复计入。**但乘子平均 1.954、训练末期代价 0.094，约束未被满足**，报告只给出经验侵入率。
5. **OOD 表**：9.4 已给出逐分布与合并均值的 mean ± sd 与 n，正文数字与表逐项一致。
6. **重新生成**：本报告、10 张图与 9 个 LaTeX 表全部由 R1 数据重新生成；所有显著性标记使用全方法族 Holm 校正。

## 16. 参考文献（仅列可查证条目；不写无法核实的 DOI）

1. Khatib, O. (1986). Real-time obstacle avoidance for manipulators and mobile robots. *The International Journal of Robotics Research*, 5(1), 90–98.
2. Fox, D., Burgard, W., & Thrun, S. (1997). The dynamic window approach to collision avoidance. *IEEE Robotics & Automation Magazine*, 4(1), 23–33.
3. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100–107.
4. Karaman, S., & Frazzoli, E. (2011). Sampling-based algorithms for optimal motion planning. *The International Journal of Robotics Research*, 30(7), 846–894.
5. Mayne, D. Q., Rawlings, J. B., Rao, C. V., & Scokaert, P. O. M. (2000). Constrained model predictive control: Stability and optimality. *Automatica*, 36(6), 789–814.
6. Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017). Constrained policy optimization. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 22–31.
7. Altman, E. (1999). *Constrained Markov Decision Processes*. Chapman & Hall/CRC.
8. Sharman, R., et al. (2014). Description and derived climatologies of automated in situ eddy-dissipation-rate reports of atmospheric turbulence. *Journal of Applied Meteorology and Climatology*, 53(6), 1416–1432.
9. Pruppacher, H. R., & Klett, J. D. (2010). *Microphysics of Clouds and Precipitation* (2nd ed.). Springer.
10. Stull, R. B. (2011). *Meteorology for Scientists and Engineers* (3rd ed.). Brooks/Cole.
11. U.S. Department of Defense (1997). *Flying Qualities of Piloted Aircraft*, MIL-HDBK-1797.
12. Federal Aviation Administration (2024). *14 CFR Part 25, Appendix C: Ice Envelope*. (regulation; no DOI)
13. Beard, R. W., & McLain, T. W. (2012). *Small Unmanned Aircraft: Theory and Practice*. Princeton University Press.
14. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347* (technical report/preprint).

> 说明：第 14 条为 arXiv 技术报告，非同行评议期刊；若期刊要求只引用正式发表记录，可仅保留 TRPO/CPO 并删除该条，正文不影响方法描述。其余条目均为正式期刊/会议/专著/标准/法规。
