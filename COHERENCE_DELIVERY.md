# Stride Quay · 批相干度分片训练交付说明

> 目标：让**分片训练**与**整段校验**使用同一口径——两路拾振器按同一时钟记录、上传时各自切片且到达顺序与原位置无关；跨片窗、重叠窗、另一通道缺采都能在全批范围内正确纳入；损失与按 `(记录, 通道, 采样位置)` 归属的梯度在任意分片/顺序/视图下与整段参考一致。
>
> 全部数值均由本仓库脚本真实运行产生，机器可读证据在 [`artifacts/coherence_verification.json`](artifacts/coherence_verification.json)，人读表在 [`artifacts/coherence_verification.md`](artifacts/coherence_verification.md)。复现：`./run_verification.sh`（或 `python3 -B verify_coherence.py`）。

## 0. 结论速览（本次实际运行，Python 3.11.2，纯标准库）

- `verify_coherence.py` 共 **23 项检查全部 PASS**；原有 10 条 Stride Quay 工作流全部仍通过；`tests/` 7 个 unittest 全部 OK。
- 5 种分片/到达/视图表示（随机切分连续视图、到达洗牌、4 种混合张量视图、固定 37 切分+跨步视图、表示间互比）对整段参考的**损失误差与梯度误差均为 0.0（逐位相同）**，远严于 1e-8 / 1e-6 的要求。
- 独立的第二套暴力 Welch 实现与共享内核的相干度/损失最大差为 **0.0**；192 个样本坐标的中心差分梯度最大误差 **8.75e-12**（另两种批次权重模式 3.25e-12）。
- 只读审计：一次全批运行恰好发生 `2 × N × 有效窗 = 2×64×37 = 4736` 次单点读取，取值与原记录 0 处不符；片段运行前后快照不变；引擎源码无 `concatenate`/`materialize`/`Tensor.values()` 调用。
- 三阶段诊断用三个刻意做错的基线验证了定位能力，且每个错误都**首先**落在预期阶段（实测数字见第 5 节）：
  - 旧的“只看单个传入视图”滑窗 → 首先差在**窗是否纳入**（37 窗只纳入 26，丢 11 个跨缝窗，损失差 1.64e-3）；
  - 去趋势 / 双边下限等频点口径错误 → 窗集完全相同，首先差在**频点结果**（`max|ΔC|=3.13e-4`；下限口径错误使有效频点从 4 个缩到 3 个，损失相对差 46.0%）；
  - 前向完全正确、梯度漏加片段偏移 → 损失差 **0.0**，但 1512 个梯度坐标中 1437 个超差（最大绝对差 4.75e-3，1041 个真梯度丢失、6 个位置凭空出现非零梯度），首先差在**梯度采样归属**。

## 1. 冻结的统一口径（分片路径与整段参考共同遵守）

### 1.1 输入契约（`stridequay/coherence/spec.py`）

- 全批共用：采样率 `fs`、窗长 `N`、步幅 `H`、窗权重 `w[0..N-1]`（实验方给定的 taper，本报告场景用对称 Hann）、频点网格 `f_k = k·fs/N`（单边 `k=0..⌊N/2⌋`）、各目标频点 `(bin k_j, 目标相干度 t_j)`、有效功率下限 `ρ`（标量，单边 PSD 口径）。
- 每条记录 `r` 给出 `RecordSpec(record_id, length, origins)`：`origins` 是**权威窗格原点**（原采样下标）。步幅用于网格生成与一致性校验，实际窗口位置一律以 `origins` 为准。
- 每个上传片段 `Fragment(fragment_id, end_id, record_id, channel∈{0,1}, offset, view)`：`view` 是一维 Stride Quay 张量，其**逻辑坐标 `i` 对应原记录位置 `offset+i`**；视图可以连续、带 offset、跨步（stride 2）、或在储存中逆序（负步长布局），读取统一走 `Tensor.at(i)` → `Layout.address`，物理布局不影响结果。

### 1.2 窗有效性（只认原记录完整性，不认片段边界）

候选窗 `(r, o)` 对两路逐点检查 `o+n`（`n=0..N-1`）在原记录中是否存在于某个片段覆盖区间（整段参考则检查 `[0, L_r)`）。**两路都完整才是有效窗**；任一通道缺采/越界即剔除并记录 `missing_channels`。跨片段接缝的窗由覆盖索引逐点路由、只读拼齐；窗永远隶属于单条记录，不存在跨记录凑窗。重叠窗（`H<N`）各自独立计入，同一原采样可被多个窗读取、其梯度在后向累加。

### 1.3 Welch 幅平方相干度（保留直流、不去趋势）

对每个有效窗 `m`：

```
z_c[m,n] = w[n] · x_c[r, o_m+n]                 # 不减均值、不去趋势；DC 原样保留
X_c[m,k] = Σ_n z_c[m,n] · exp(-2π i k n / N)
D        = fs · Σ_n w[n]²                        # 窗能量归一
q_k      = 1  (k=0；或 N 偶且 k=N/2 Nyquist)，否则 q_k = 2   # 单边因子
p_c[m,k] = q_k · |X_c[m,k]|² / D                 # 单边 PSD 周期图
p_xy[m,k]= q_k · X_0[m,k] · conj(X_1[m,k]) / D   # 单边互谱周期图
```

批次加权 Welch（默认 `window_equal`，即“各记录的有效窗在同一个批次内等权”，每个有效窗权重 `μ_m=1/W`）：

```
P_c[k] = Σ_m μ_m p_c[m,k]；  Q[k] = Σ_m μ_m p_xy[m,k]
C[k]   = |Q[k]|² / (P_0[k] · P_1[k])
```

> 说明：单边因子 `q_k` 在相干度分子分母中同比例出现，故 `C` 对单边/双边因子不变；但**门控必须用单边 PSD**，这正是 B2 错误基线能造成实质差异的原因。

另提供两种显式权重模式并同样通过不变量与梯度校验：`record_equal`（记录内等权 Welch 后各非空记录等权汇总）与 `per_record_mse`（每条记录各自 Welch，损失在全部有效“记录×频点”对上平均）。默认交付口径取题面直译的 `window_equal`。

### 1.4 有效目标频点与损失

目标 bin `k_j` 仅当 `P_0[k_j] > ρ` **且** `P_1[k_j] > ρ`（严格“高于下限”，两路 AND）时为本批有效频点，记集合 `V`。

```
L = (1/|V|) · Σ_{j∈V} (C[k_j] - t_j)²
```

`V` 为空（或没有任何有效窗、或没有目标频点）时：`L = 0.0`，且**所有坐标梯度严格返回 0.0**（不做反向）。门控是前向选择，反向只穿过被交付的频点项；阈值附近的不可微切换不在训练梯度定义内（测试数据均远离阈值）。

### 1.5 梯度与归属

`stridequay/coherence/engine.py` 实现上述算子的**精确伴随**：由 `dL/dC = 2(C-t)/|V|` 出发，经 `C=|Q|²/(P0P1)`、加权 Welch 聚合、DFT 正变换的共轭转置，得到每个窗内每个 taper 样本的 `∂L/∂z`，再由 `z=w·x` 得 `∂L/∂x = w·∂L/∂z`，按 `(r, c, o+n)` 散射累加。重叠窗对同一位置的贡献按规范窗序累加；未被任何有效窗触及的数组项保持初始化的 `0.0`。诊断用的去趋势注入还正确实现了 `u_n=x_n-mean(x)` 的均值雅可比。

输出两层梯度：

- `BatchResult.gradients[record_id][channel]`：长度等于原记录长度的稠密梯度，坐标即原采样位置；
- `BatchResult.end_gradients[end_id][fragment_id]`：与片段逻辑样本对齐的局部梯度 `g_local[i] = g_dense[offset+i]`，供各端在不接触其他片段的情况下取走自己的梯度（冗余重叠片段各自拿到同一全局位置梯度）。

## 2. 架构：同一内核，两个只读数据源

| 文件 | 职责 |
| --- | --- |
| `stridequay/coherence/spec.py` | 配置/目标点/记录/片段契约、频点网格解析、权重模式 |
| `stridequay/coherence/sources.py` | `WholeRecordSource`（整段参考）与 `FragmentSource`（片段覆盖索引 + `Tensor.at` 只读路由）、`ReadAuditor` |
| `stridequay/coherence/engine.py` | 规范窗计划、DFT/Welch/门控/MSE、解析反向梯度、三种权重模式 |
| `stridequay/coherence/reference.py` | `run_whole_reference(...)` 公开整段校验入口 |
| `stridequay/coherence/sharded.py` | `run_sharded_batch(...)` 分片入口与按端/片段梯度交付 |
| `stridequay/coherence/diagnose.py` | 三级诊断 `diagnose_against_reference`、`assert_invariance`、梯度图比对 |
| `verify_coherence.py` | 23 项验收、独立参考、有限差分、缺口/跨缝场景、三个错误基线、产出 JSON/MD |
| `tests/test_coherence.py` | 7 个 unittest（视图别名、不变量、零梯度、空规则、诊断定位、fast 轮廓） |
| `coherence_demo.py` | 纯公开 API 的最小端到端示例，打印 JSON |
| `artifacts/coherence_verification.{json,md}` | 本次实测机器/人读证据 |

**为什么分片与整段天然同口径**：两条路径调用的是同一个 `run_coherence_batch`，连窗任务顺序都固定为“记录顺序 × 记录内 origins 顺序”；片段到达顺序只影响 `fragments` 列表顺序，而 `FragmentSource` 内部按 `(offset, fragment_id)` 建覆盖索引，引擎从不遍历到达序列做数学。改变切分/顺序/视图只改变每个原位置的读取路由，不改变每个窗的样本序列（按 `n=0..N-1` 读取）与归约顺序，因此结果逐位一致。

**“片段留在各端、禁止复制/重建”的兑现方式与证据**：

1. 引擎层只通过 `SampleSource.has/read` 访问数据；`FragmentSource.read` 对单个原位置调用一次 `fragment.view.at(local_index)`，没有任何拼接或整段物化；
2. `verify_coherence.py` 的源码策略扫描对 `engine/sharded/sources/diagnose` 四个文件正则禁止 `concatenate(`、`materialize(`、`.view.values()`、`import numpy`，本次违规列表为空；
3. `ReadAuditor` 实测全批读取次数恰为 `2·N·W = 4736`（只可能是有效窗的窗内样本；重叠窗重复读是滑窗的正常只读访问），且每个读出值等于原记录对应位置；
4. 运行前后对 27 个片段做 `view.values()` 快照比对，片段未被修改；
5. 缺口场景中 `gap-rec01-c1-140-150 / 150-185 / 185-224` 三个片段共同支撑跨缝窗 `(rec01, o=144)`（区间 `[144,208)`），审计在该窗内观察到来自 ≥2 个片段的读取。

## 3. 复现方式

```sh
# 一键：编译 + 原十条工作流 + unittest + 23 项全量验收 + demo
./run_verification.sh

# 或单独运行证据脚本（退出码非 0 即有检查失败）
python3 -B verify_coherence.py                 # 全量，写 artifacts/
python3 -B verify_coherence.py --fast           # 快速烟雾轮廓
python3 -B -m unittest discover -s tests -v     # 回归单测
python3 -B coherence_demo.py                    # 端到端示例 JSON
```

环境仅需 Python 3.11 标准库（与仓库既有约束一致，未使用 numpy/scipy/BLAS）。

## 4. 验收场景与整段参考实测

固定随机种子 `20261210` 生成 3 条双路记录，长度 `[256, 300, 200]`；`fs=1000 Hz`、`N=64`、`H=16`（75% 重叠）、对称 Hann 窗；目标 bin `[4, 8, 12, 16, 24, 32]`（对应 46.875 / 125 / 187.5 / 250 / 375 / 500 Hz，含 Nyquist），目标相干度 `[0.92, 0.78, 0.55, 0.88, 0.35, 0.66]`。信号含两路共享的 125/250 Hz 振动分量（固定 2 样本传感器延迟，跨记录相位关系一致）、共享直流 0.35、各通道独立分量与独立高斯噪声。下限按固定规则取在最弱两个单边 PSD 与第三弱之间，实测 `ρ=1.4784554751666392e-4`，形成混合门控。

整段参考（37 个两路完整窗 = 13+15+9）实测：

| bin | 频率 Hz | 参考 C | 通道0 单边 PSD | 通道1 单边 PSD | `>ρ` 双路 | 交付 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 46.875 | 0.015945 | 1.546e-04 | 1.173e-04 | 否（通道1） | 否 |
| 8 | 125.0 | **0.980313** | 2.157e-02 | 2.002e-02 | 是 | 是 |
| 12 | 187.5 | 0.712947 | 5.974e-03 | 4.248e-03 | 是 | 是 |
| 16 | 250.0 | **0.982709** | 1.201e-02 | 1.235e-02 | 是 | 是 |
| 24 | 375.0 | 0.013202 | 3.120e-03 | 1.784e-04 | 是 | 是 |
| 32 | 500.0 | 0.064188 | 6.096e-05 | 3.565e-03 | 否（通道0） | 否 |

有效频点 `V=(8,12,16,24)`，**整段参考损失 `L*=0.0476647616486778`**（手算口径：四项 MSE 平均，与程序一致）。共享强频点相干度 0.98 量级、噪声/独立分量频点接近 0.01，数值符合信号构造预期。

### 4.1 不变量矩阵（对整段参考，阈值 损失 1e-8 / 梯度 1e-6）

| 分片/表示变体 | 损失绝对误差 | 损失相对误差 | 梯度最大绝对误差 | 梯度最大相对误差 | 超差坐标 |
| --- | --- | --- | --- | --- | --- |
| 随机切分·连续片段（27 片，3 端） | 0.0 | 0.0 | 0.0 | 0.0 | 0 / 1512 |
| 同批片段到达顺序洗牌 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| 4 种混合可读视图（连续/select offset/offset Storage/stride2）+ 异切分 + 洗牌 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| 固定 37 切分 + offset/strided 视图 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| 另一分片变体与首个分片互比 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| 缺口场景（rec01 通道1 `[100,140)` 缺采）分片 vs 带覆盖信息的整段参考 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| `record_equal` 模式分片 vs 参考 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| `per_record_mse` 模式分片 vs 参考 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |

要求是“绝对误差**或**相对误差 ≤ 阈值”；实测在共享内核与规范归约序下为逐位相同，误差为 0。

### 4.2 梯度正确性与零归属

- 小案例（1 记录 L=96、N=32、H=8、9 窗、4 目标 bin）对**全部 192 个样本坐标**做中心差分（`ε=1e-5`）：解析梯度最大绝对误差 **8.75e-12**；`record_equal`/`per_record_mse` 抽样坐标最大误差 **3.25e-12**。
- 全场景中 40 个不属于任何有效窗的原位置（rec02 尾 12 位×2 通道、rec03 尾 8 位×2 通道）梯度全部严格等于 `0.0`（`== 0.0`，非近似）。
- `ρ=1e12` 全频点被门控：整段与分片损失均为 `0.0`，稠密梯度与全部端/片段交付梯度全零。
- 通道 1 片段完全缺失：37 个候选窗全部无效，`valid_windows=0`，损失与梯度全零。
- 缺口规则实测：rec01 孔 `[100,140)` 使原点 `{48,64,80,96,112,128}` 共 6 窗失效（与手工交集计算一致）；跨缝窗 `(rec01,144)` 正确保留并跨 3 个片段读取；该场景读取 `3968=2·64·31` 次。

## 5. 差异首先出现在哪一层：三个错误基线的实测分级

`diagnose_against_reference(ref, candidate)` 按固定顺序检查并在**首个**超差阶段停止下钻：①窗键集合（精确）→ ②逐频点 `C/PSD/门控 mask`（容差 1e-10）→ ③坐标梯度图（1e-6，含“参考为零候选非零”的凭空梯度与“参考非零候选为零”的丢失梯度计数）。三个基线都在同一批真实数据上运行。

### 5.1 基线 A —— 沿用旧 Stride Quay 单视图滑窗（差异首阶：窗是否纳入）

做法：对每个到达片段直接调用既有 `stridequay.windows(view, 0, N, step=H)`，以“片段本地网格 `0,H,2H…` + `fragment.offset`”得到全局原点，再要求两路在同一全局原点各有一个片内窗。切片为 128 样本对齐大块（两路同切分、到达洗牌）。

实测：

- 参考有效窗 **37**，基线只得到 **26**；**恰好丢失 11 个跨切片接缝窗**，且无多余窗：
  `rec01: {80,96,112}`；`rec02: {80,96,112,208,224}`；`rec03: {80,96,112}`（例如 `(rec01,o=80)` 窗区间 `[80,144)` 跨过 128 接缝；而 `o=64` 窗恰在接缝处结束、`o=128` 窗恰从接缝开始，均被正确保留——定位与几何完全吻合）。
- 损失 `L_ref=0.047664761649`，`L_A=0.046027275278`，**绝对差 1.637e-3、相对差 3.44%**。
- 诊断在第 1 级即判 `window_inclusion` FAIL，频点/梯度阶段标记 skipped。

**对修正的影响**：这一层的缺陷是**规划与覆盖路由**，不是谱公式也不是反传。修正必须把“每个传入视图各自滑窗”换成“以记录级 origins 为唯一计划、用片段覆盖索引按原位置解析整窗并做双路完整性判定”。若误判成频点问题去调 PSD 归一/窗函数，或误判成优化问题去调学习率，都无法恢复这 11 个窗的贡献；而且由于丢失的是跨缝窗，改变分片切分还会让损失随切分漂移——这正是题面要求消除的现象。本交付的 `FragmentSource` + 规范计划即该修正，矩阵 4.1 证明任意切分下窗集与参考一致。

### 5.2 基线 B1 —— 去均值/去趋势口径（差异首阶：频点结果）

做法：窗集与参考**完全相同（37/37）**，仅在加 taper 前减去每个窗的原始均值（等价 `detrend='constant'` 的错误口径，违反“保留直流、不去趋势”）。

实测：

- 窗阶段 PASS；6 个目标频点相干度最大绝对差 **3.133e-4，出现在 bin 4（最低目标频点，紧邻 DC）**；PSD 漂移 1.97e-6 / 2.92e-6；门控 mask 不变（`[8,12,16,24]`）。
- 损失 `L_B1=0.047677460097`，绝对差 **1.270e-5**（相对 2.66e-4）。

**对修正的影响**：窗纳入已正确时，残差只能来自谱口径。去趋势对低频（尤其 DC 邻近 bin）影响最大，这与“保留直流”的要求直接相关；修正点在 DFT 前预处理与归一，应逐频点比对 `C[k]`/PSD 而不是只看损失标量——本例损失只差 1e-5 量级，单看总损失很容易被当成浮点噪声放过。

### 5.3 基线 B2 —— 功率下限按双边 PSD 计（差异首阶：频点门控集合）

做法：窗集、相干度公式全部不变（`max|ΔC|=0.0`），仅把门控用的 PSD 换成双边口径（内部因子少乘 2）。

实测：

- 相干度向量逐值相同，但门控 mask 由 `[8,12,16,24]` 变为 `[8,12,16]`：bin 24 通道1 的单边 PSD `1.784e-4` 仅略高于下限 `1.478e-4`，折成双边 `8.92e-5` 后低于下限，于是该频点被错误剔除。
- 损失 `L_B2=0.025742079240`，绝对差 **2.192e-2、相对差 46.0%**（有效项从 4 个变 3 个，MSE 归一化也随之改变）。

**对修正的影响**：相干度本身对单边/双边公共因子不敏感，所以“C 数值一样”不能证明门控正确；下限口径错误会改变**交付频点集合**并放大损失差异。修正必须把门控明确作用在单边 PSD、两路 AND、严格不等号，并在诊断中同时比对 `valid_bins`/mask。

### 5.4 基线 C —— 梯度的采样归属错误（差异首阶：梯度归属；损失完全照对）

做法：前向直接使用正确参考结果（损失、C、mask、窗集全部相同，`loss_abs=0.0`），但模拟分片回传时的典型归属错误——片段局部梯度向量被当作记录全局向量，**散射时漏掉 `fragment.offset`**（按局部下标 `0..ℓ-1` 写入记录梯度数组，多片段还会在低位碰撞累加）。使用 `frags_r1` 的 27 个片段构造错误稠密图。

实测：

- 第 1、2 级 PASS（窗集相同、`max|ΔC|=0`、mask 相同、损失差 0）；
- 第 3 级 FAIL：1512 个坐标中 **1437 个**超出 `1e-6` 容差；梯度最大绝对差 **4.754e-3**、最大相对差 **1.97**；`spurious_nonzero=6`（参考为零、错误图凭空非零的坐标）、`lost_nonzero=1041`（参考非零、错误图置零的坐标）；最坏坐标 `('rec02', 1, 14)`。
- 对照：正确实现的 `end_gradients` 与稠密梯度切片逐片段相等（检查 `end_gradient_delivery_coordinates` PASS）。

**对修正的影响**：这是最隐蔽的一类——**整段校验损失与分片训练损失完全一致，前向指标无法暴露归属错误**；若只监控损失，训练会在错误的原采样位置上更新（低位样本被多片段重复累加、高偏移位置梯度丢失），且“未参与样本梯度为零”的不变量被破坏。修正点在反向散射的坐标映射：每个窗贡献必须加到 `grad[record][channel][origin+n]`，片段交付必须用 `offset+i` 回切，并以坐标级梯度比对（含零梯度计数）作为合并门槛。本交付的解析反传 + `build_end_gradients` + `compare_gradient_maps` 正是该修正与回归网。

### 5.5 分级判断如何指导修复（本次结论）

| 观察到的首个分歧阶段 | 实际证据 | 应修的层 | 不应做的事 |
| --- | --- | --- | --- |
| `window_inclusion` | 窗键集合不等（A：-11 跨缝窗） | 记录级原点计划 + 片段覆盖路由 + 双路完整性 | 不改 Welch 公式/窗权重；不调优化器 |
| `frequency_results` | 窗集等但 C/PSD/mask 不等（B1/B2） | 直流/去趋势、归一、单边因子、下限门控 | 不重写窗规划；不用损失标量代替逐频点比对 |
| `gradient_attribution` | 前向全同、梯度坐标超差（C） | 原坐标散射、offset 映射、重叠累加、零梯度 | 不因损失一致就判定分片正确；必须跑梯度级校验 |

诊断工具按该顺序输出 `first_failing_stage` 与中文处置建议（`DiagnosisReport.recommendation`），使“差异首先出现在哪”直接决定修改位置，而不是靠猜。

## 6. 公开 API 速览

```python
from stridequay import (
    CoherenceConfig, config_from_bins, RecordSpec, Fragment,
    WholeRecordSource, FragmentSource, ReadAuditor,
    run_whole_reference, run_sharded_batch,
    diagnose_against_reference, assert_invariance,
)

cfg = config_from_bins(
    fs=1000.0, window_length=64, stride=16,
    window_weights=hann(64),                 # 实验方窗权重
    target_bins=(8, 12, 16),                 # 频点网格上的目标 bin
    target_coherence=(0.9, 0.6, 0.8),
    power_floor=1.5e-4,                      # 单边 PSD 下限（两路 AND，严格 >）
    weighting="window_equal",                # 默认；另见 record_equal / per_record_mse
)
specs = [RecordSpec("rec-1", 256, (0, 16, 32, ...))]   # 每条记录的窗格原点

# 整段校验（公开口径）：channel_data = {rid: (Tensor/Length序列, Tensor/序列)}
ref = run_whole_reference(cfg, specs, channel_data)
print(ref.loss, ref.coherence, ref.valid_bins)
g = ref.gradients["rec-1"][0]               # 按原采样位置的梯度（长度=记录长）

# 分片训练：片段留在各端，view 可为任意 Stride Quay 一维逻辑视图
fragments = [Fragment("f1", "end-a", "rec-1", 0, offset=0, view=tensor((...), ...)), ...]
shard = run_sharded_batch(cfg, specs, fragments, auditor=ReadAuditor())
assert_invariance(ref, shard)                # 不满足 1e-8/1e-6 即抛 AssertionError
local_grad = shard.end_gradients["end-a"]["f1"]   # 与片段逻辑样本对齐，i <-> offset+i

report = diagnose_against_reference(ref, buggy_result)
print(report.first_failing_stage)           # window_inclusion / frequency_results / gradient_attribution / matched
```

## 7. 验证边界与工程说明

- 实现仅用 Python 标准库与本仓库的 Stride Quay 视图/储存 API；浮点为进程内 Python `float`（IEEE-754 double）。分片与参考因共用内核、规范序和相同读值而**逐位一致**；跨机器/不同求和顺序的独立实现预期仍在 1e-12 量级，满足题面容差。
- 门控掩码在一次前向中固定；反向不穿过“是否过门限”的离散选择，这与训练中把有效频点集合视为本次批次定义一致。需要对下限可微的变体不在本口径内。
- 规模说明：DFT 为直接求和 `O(J·N)` 每窗（`J` 为目标 bin 数），当前验收场景（3 记录、37 窗、N=64、J=6）全量脚本含 192 次有限差分约 1–2 分钟；更大规模可在后续把窗内核替换为 FFT 或端侧谱聚合，但**窗计划、门控、归约顺序与坐标散射契约不变**。
- 本交付未改动原有 10 条工作流与既有模块行为，仅新增 `stridequay/coherence/` 子包、根目录验收/示例/脚本与 `tests/`，并在 `stridequay/__init__.py` 追加导出；`python3 -m compileall`、`example.py`、unittest 与全量验收均退出码 0。

## 8. 交付清单

- 新增库代码：`stridequay/coherence/{__init__,spec,sources,engine,reference,sharded,diagnose}.py`，并在 `stridequay/__init__.py` 导出公开 API。
- 验收与证据：`verify_coherence.py`（可独立运行，退出码即结论）、`artifacts/coherence_verification.json`、`artifacts/coherence_verification.md`。
- 测试与示例：`tests/test_coherence.py`、`coherence_demo.py`、`run_verification.sh`。
- 文档：本文件、`README.md` 新增章节、`PROJECT_SPEC.md` 新增“批相干度分片训练”职责与不变量。
