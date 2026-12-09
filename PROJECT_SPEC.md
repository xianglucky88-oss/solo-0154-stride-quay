# Stride Quay · 项目规格

推理运行时用形状、偏移、步长和储存区描述同一批张量。切片、转置及广播携带别名关系；写入前判断目的布局是否可安全写，且读取保留调用开始值。对相同矩阵提供逐元素、归约、矩阵乘和共享内存诊断。

## API 与数据

使用 Python 浮点数与进程内储存。布局诊断支持共享区间分析。易混淆的重叠目标会被拒绝，不能直接调用 BLAS 或设备内核。

公开入口为 `overlap`、`assign`、`slabs`、`broadcast`、`concatenate`、`tensor`、`describe`、`diagonal`、`map_binary`、`gather`、`Layout`、`linear`、`materialize`、`matmul`、`softmax`、`pad`、`permute`、`sum_axis`、`reshape`、`scatter_add`、`select`、`Storage`、`Tensor`、`windows`。

## 生产工作流

### 负步长切片

可通过 `python3 -B example.py slice_view` 执行。有步进的翻转与空切片保留坐标语义。
边界与不变量。超出边界的切片产生有效空视图。负步长起点与空视图偏移需要分别处理。

### 重叠赋值

可通过 `python3 -B example.py opposing_write` 执行。源值以调用开始时的视图为准。
边界与不变量。写入会改变尚未读取的物理单元。重叠视图的遍历序会改变无快照结果。

### 广播写入检查

可通过 `python3 -B example.py broadcast_output` 执行。广播零步长可以读并进行逐元素计算。
边界与不变量。广播目的视图拒绝普通逐点赋值。多个逻辑位置可指向一个物理地址。

### 转置重排

可通过 `python3 -B example.py transposed_reshape` 执行。复制后可重排并保留逻辑展平顺序。
边界与不变量。不兼容的转置布局无法无复制重排。连续逻辑遍历序和物理连续性可能不同。

### 滑窗视图

可通过 `python3 -B example.py sliding` 执行。重叠窗口保留读取顺序并能归约。
边界与不变量。重叠视图不可直接作为普通写入目标。窗口重叠与窗口跨度相互独立。

### 索引汇集与散加

可通过 `python3 -B example.py indexed_accumulation` 执行。重复索引累加且非法更新保持原数据。
边界与不变量。一个非法索引会使整个更新失败。重复目标的归约顺序影响浮点结果。

### 轴归约与归一

可通过 `python3 -B example.py reduction` 执行。转置视图按逻辑指定轴计算稳定 softmax。
边界与不变量。归一总和应在浮点容差内等于一。物理邻接方向可能与归约轴不同。

### 批量线性变换

可通过 `python3 -B example.py batched_linear` 执行。接受非连续输入并保持预期输出顺序。
边界与不变量。尺寸不匹配应在计算前拒绝。逻辑批维与矩阵求和维需要独立解析。

### 填充与拼接

可通过 `python3 -B example.py pad_join` 执行。拼接遵循轴序且边界填充值可观察。
边界与不变量。非拼接维不一致则拒绝。空分块也占一个输入段位置。

### 对角线和布局诊断

可通过 `python3 -B example.py diagonal_write` 执行。写入对角线更新对应母张量元素。
边界与不变量。超出矩形的对角偏移返回空视图。跨度交集不保证物理地址交集。

## 源码职责

- `stridequay/__init__.py`。公开 API 导出。
- `stridequay/aliasing.py`。实现 overlap。
- `stridequay/assignment.py`。实现 assign。
- `stridequay/axis.py`。实现 axis_number。
- `stridequay/axis_views.py`。实现 slabs。
- `stridequay/broadcast.py`。实现 common_shape、broadcast。
- `stridequay/concatenate.py`。实现 concatenate。
- `stridequay/coordinates.py`。实现 coordinates、checked_coordinate。
- `stridequay/creation.py`。实现 tensor。
- `stridequay/diagnostics.py`。实现 describe。
- `stridequay/diagonal.py`。实现 diagonal。
- `stridequay/elementwise.py`。实现 map_binary。
- `stridequay/gather.py`。实现 gather。
- `stridequay/injectivity.py`。实现 distinct_addresses。
- `stridequay/layout.py`。实现 Layout。
- `stridequay/linear.py`。实现 linear。
- `stridequay/materialize.py`。实现 materialize。
- `stridequay/matmul.py`。实现 matmul。
- `stridequay/normalization.py`。实现 softmax。
- `stridequay/padding.py`。实现 pad。
- `stridequay/permutation.py`。实现 permute。
- `stridequay/reduction.py`。实现 sum_axis。
- `stridequay/reshape.py`。实现 reshape。
- `stridequay/scatter.py`。实现 scatter_add。
- `stridequay/selector.py`。实现 expand_selectors。
- `stridequay/shape.py`。实现 checked_shape、size。
- `stridequay/slicing.py`。实现 select。
- `stridequay/span.py`。实现 occupied_span。
- `stridequay/storage.py`。实现 Storage。
- `stridequay/strides.py`。实现 row_major、is_contiguous。
- `stridequay/view.py`。实现 Tensor。
- `stridequay/windows.py`。实现 windows。
- `stridequay/writes.py`。实现 write_values。
- `stridequay/beamforming.py`。实现分布式复数波束学权：`ComplexTensor` 复数频谱容器、纯标准库复数矩阵核、分帧 DFT 桥接、单位响应约束的脊协方差闭式解、混合帧重建 MSE、穿过求解的解析频谱梯度、端点定长统计协议与通信计量。
- `beam_example.py`。分布式波束工作流的端到端校验与 JSON 报告；`tests/test_beamforming.py` 为 19 个 unittest 用例。

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。`beam_distributed` 工作流与 `tests/test_beamforming.py` 覆盖新增复数学权能力；运行 `python3 -B -m unittest tests.test_beamforming -v` 可复现全部断言与有限差分梯度核对。

### 分布式校准学权

可通过 `python3 -B example.py beam_distributed` 或 `python3 -B beam_example.py` 执行。各工作端保留本端校准帧与混合帧频谱，只交换定长充分统计。

数学与不变量。

- 频谱布局为 `(F, T, M)`：频点、帧、声道；每个频点一组复数权重 `w[f]`，对目标导向矢量保持 `a[f]^H w[f] = 1`。
- 目标函数为全批校准帧平均输出功率加正强度脊惩罚：`J_f(w) = w^H (S_f/N + λI) w`，`S_f = Σ_t x[f,t]x[f,t]^H`，`λ > 0`；闭式解 `w = A^{-1}a / (a^H A^{-1}a)`，最优值 `J_f* = 1/(a^H A^{-1}a)`，KKT 残差在浮点容差内为零。
- 对带干净参考 `R[f,t]` 的混合帧输出 `ŷ[f,t] = w[f]^H X_mix[f,t]`，训练结果报告 `mean_{f,t} |ŷ - R|²` 与逐频点均值。
- 损失对混合频谱的梯度为 `G_mix[f,t,m] = 2c E[f,t] w[f,m]`（`c = 1/(F T_m)`，实坐标复数梯度约定）；对校准频谱的梯度经 `S → A → Q → w` 隐式微分得到，解析值与中心有限差分一致到约 `1e-10`；另提供校准最优损失本身的频谱梯度。
- 分布协议：端上传 `S_k`（`F×M×M` 复数）与帧数；协调端聚合后下发 `w`；混合端上传未归一化下游向量 `Σ X_mix conj(E)`（`F×M`）与误差能量；协调端计算伴随 `h = -Q g + d Re(g^H w) w` 并下发；各端在本地计算本端帧梯度。
- 同一帧集合的 contiguous/interleaved/random 三种分帧归属给出与集中训练一致的损失、权重和按帧切片的本地梯度（差异约 `1e-15`）；`CommLog` 表明 `F、M、K` 固定时交换标量单元数不随帧数增长。

边界与不变量。`λ` 必须为正实数；形状不匹配在计算前拒绝；`λI` 保证 `A` 正定，消元不奇异；空帧组与仅校准/仅混合端点可组合；复数按两个实标量计入交换量。
