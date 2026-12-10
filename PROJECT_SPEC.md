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

## 批相干度分片训练（coherence 子包）

新增 `stridequay/coherence/`，把单视图滑窗扩展为全批、跨片、跨通道缺采的 Welch 幅平方相干度训练口径，分片训练与整段校验共用同一内核。

- `stridequay/coherence/spec.py`。`CoherenceConfig`、`TargetPoint`、`RecordSpec`、`Fragment`；频点网格解析与三种批次等权模式（`window_equal` 默认、`record_equal`、`per_record_mse`）。
- `stridequay/coherence/sources.py`。`SampleSource` 协议、`WholeRecordSource`（整段参考）、`FragmentSource`（按片段覆盖与 `Tensor.at` 逻辑坐标只读路由）、`ReadAuditor`。
- `stridequay/coherence/engine.py`。共享 Welch 内核：窗完整性计划（规范序）、保留直流/不去趋势 DFT、单边 PSD 与相干度、双路功率下限门控、批次 MSE、精确伴随梯度到 `(记录, 通道, 采样位置)` 的散射。
- `stridequay/coherence/reference.py`。`run_whole_reference` 公开整段校验入口。
- `stridequay/coherence/sharded.py`。`run_sharded_batch` 与按端/片段回填的坐标梯度交付。
- `stridequay/coherence/diagnose.py`。`diagnose_against_reference` 三级诊断（窗纳入 → 频点结果 → 梯度归属）与 `assert_invariance` 阈值校验。

边界与不变量：候选窗只来自每条记录给定的窗格原点；两路在原记录内全部样本可读才有效；跨片窗按原位置逐点只读拼装；不跨记录凑窗；引擎层不调用 `concatenate`/`materialize`/`Tensor.values()`，不复制片段或重建整段双路记录（由 `verify_coherence.py` 的读取审计与源码策略扫描验证）。无有效目标频点或无有效窗时损失与梯度全零；未参与任何有效窗的采样梯度严格为 `0.0`。验收脚本 `verify_coherence.py` 以独立暴力 Welch、全样本中心差分、分片/到达顺序/视图不变量（损失 1e-8、梯度 1e-6）和三类错误基线的分级诊断产出 `artifacts/` 证据。

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。`verify_coherence.py` 与 `tests/test_coherence.py` 覆盖批相干度子包的数值一致性、梯度正确性与分片不变量。
