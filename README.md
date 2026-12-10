# Stride Quay

推理运行时用形状、偏移、步长和储存区描述同一批张量。切片、转置及广播携带别名关系；写入前判断目的布局是否可安全写，且读取保留调用开始值。对相同矩阵提供逐元素、归约、矩阵乘和共享内存诊断。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q stridequay example.py
python3 -B example.py
python3 -B example.py slice_view
```

应用可以从 `stridequay` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 可运行工作流

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
| `slice_view` | 负步长切片 | 有步进的翻转与空切片保留坐标语义 |
| `opposing_write` | 重叠赋值 | 源值以调用开始时的视图为准 |
| `broadcast_output` | 广播写入检查 | 广播零步长可以读并进行逐元素计算 |
| `transposed_reshape` | 转置重排 | 复制后可重排并保留逻辑展平顺序 |
| `sliding` | 滑窗视图 | 重叠窗口保留读取顺序并能归约 |
| `indexed_accumulation` | 索引汇集与散加 | 重复索引累加且非法更新保持原数据 |
| `reduction` | 轴归约与归一 | 转置视图按逻辑指定轴计算稳定 softmax |
| `batched_linear` | 批量线性变换 | 接受非连续输入并保持预期输出顺序 |
| `pad_join` | 填充与拼接 | 拼接遵循轴序且边界填充值可观察 |
| `diagonal_write` | 对角线和布局诊断 | 写入对角线更新对应母张量元素 |

使用 Python 浮点数与进程内储存。布局诊断支持共享区间分析。易混淆的重叠目标会被拒绝，不能直接调用 BLAS 或设备内核。

## 分片留一正交对齐（`stridequay.procrustes`）

两套编码器对同一批样本给出成对向量 `X`、`Y`。每个样本的留出误差是该对向量在正交对齐后的平方距离，对齐变换 `Q = U V^T` 只由同批其余样本的正交 Procrustes 拟合（交叉协方差的 SVD）确定。子包交付全部留出误差的均值，以及它对两边原始向量的梯度。

- 留一交叉协方差是全局交叉协方差的秩-1 降阶，因此每端只做汇总量 all-reduce：两个 `d×d` 矩阵、三个标量和一个唯一性标志。维度 `d` 与工作端数固定时，跨端交换的数值项总数为 `2d²+4`，不随样本数增长，原始向量从不离开所属端。
- 某个留一拟合的交叉协方差不满秩时变换不唯一，整批抛出 `NonUniqueAlignment`，不返回部分结果。
- 所有归约量都是普通求和，分片结果与集中训练一致，且对样本排列不变。一维（`O(1) = {+1,-1}` 是离散选择，无可用梯度）显式拒绝。
- 纯标准库实现，SVD 用单侧 Jacobi 旋转手写完成。验证见 `tests/test_procrustes.py`（含对两边向量的有限差分梯度对拍）。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
