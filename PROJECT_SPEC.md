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

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。

## 分片留一正交 Procrustes（`stridequay/procrustes/`）

两套编码器为同一批样本各生成一组 `d` 维向量。样本 `i` 的留出误差为 `e_i = ‖x_i − Q₋ᵢ y_i‖²`，其中 `Q₋ᵢ` 是仅由其余 `n−1` 个样本拟合的正交变换，目标是最小化这些样本的距离平方和。交付 `mean_i e_i` 及其对每个 `x_i`、`y_i` 的梯度。

### 数学约定

- 交叉协方差 `K = Σ_k x_k y_kᵀ`，留一矩阵 `K₋ᵢ = K − x_i y_iᵀ`，`M₋ᵢ = K₋ᵢ/(n−1) = U diag(s) Vᵀ`，拟合 `Q₋ᵢ = U Vᵀ`。
- 唯一性：`K₋ᵢ` 满秩当且仅当拟合唯一。任一样本不满秩即整批不可训练。满秩时极因子在重复奇异值处仍可微，分母恒为 `s_p+s_q > 0`。
- 极因子切空间 `dQ = U Ω̃ Vᵀ`，其中 `Ω̃_pq = (C̃_pq − C̃_qp)/(s_p+s_q)`、`C̃ = Uᵀ dM V`。
- 单拟合敏感度 `G_i = ∂e_i/∂K₋ᵢ = −2/(n−1) U Ω̃ Vᵀ`，其中 `Ω̃` 取 `a=Uᵀx_i`、`b=Vᵀy_i` 的 `a_p b_q − a_q b_p`。
- 样本 `j` 的梯度：K 通道（全局 `G_K=ΣG_i` 减去自身降阶项）加留出对的直接项；`gx_j` 直接项 `2(x_j−Q_jy_j)`，`gy_j` 直接项 `2(y_j−Q_jᵀx_j)`，整体乘 `1/n`。

### 通信与分片

公开入口为 `train_mesh`、`train_centralized`、`Communicator`、`NonUniqueAlignment`、`jacobi_svd`、`gram_schmidt`。每个工作端只向集合通信提交本地汇总量，绝不提交原始向量：

1. `K`（`d²` 项）、`Σ‖x‖²`、`Σ‖y‖²` 三次 sum-all-reduce；
2. 唯一性标志、`G_K`（`d²` 项）、本地二次型标量和三次 sum-all-reduce。

合计 `2d²+4` 个数值项，与样本数和分片划分无关（仅随 `d` 变化）。归约全为求和，故分片结果等于集中训练，且排列不变。`Communicator` 用线程屏障在单进程内模拟，`exchanged_items` 记录交换项数。

### 源码职责

- `procrustes/linear.py`：稠密矩阵小工具、Gram-Schmidt、单侧 Jacobi SVD（含 U/V 行列式对齐，保证 `Q=UVᵀ` 自洽）。
- `procrustes/comm.py`：`Communicator` 线程安全集合通信、`NonUniqueAlignment`。
- `procrustes/loo.py`：留一拟合、唯一性判定、敏感度与端到端梯度、`train_mesh`/`train_centralized`。

### 验证边界

`tests/test_procrustes.py` 覆盖 SVD 重建与正交性、d=2..5 的有限差分梯度对拍（两边向量）、分片与集中结果一致、排列不变、通信项不随样本数增长、空分片、重复奇异值可训练，以及秩亏损与 d=1 的拒绝。维度小于二显式报错。
