# Stride Quay

推理运行时用形状、偏移、步长和储存区描述同一批张量。切片、转置及广播携带别名关系；写入前判断目的布局是否可安全写，且读取保留调用开始值。对相同矩阵提供逐元素、归约、矩阵乘和共享内存诊断。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q stridequay example.py beam_example.py tests
python3 -B example.py
python3 -B example.py slice_view
python3 -B example.py beam_distributed
python3 -B beam_example.py
python3 -B -m unittest tests.test_beamforming -v
```

应用可以从 `stridequay` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 分布式复数波束学权

`stridequay/beamforming.py` 在仅标准库的复数内核上补齐了“从各端校准帧学权重”的能力（既有 `Storage` 只保存 `float`，复数频谱由 `ComplexTensor` 承载；时间域分帧仍走 `windows`/`tensor`/`materialize`）：

- 每个频点 `f` 一组复数权重 `w[f]`，对指定导向矢量满足单位响应 `a[f]^H w[f] = 1`；
- 最小化全批噪声校准帧平均输出功率加正强度脊惩罚：`w^H (S/N + λI) w`，闭式解 `w = A^{-1}a / (a^H A^{-1}a)`；
- 对带干净参考的混合帧给出复数重建误差平方幅度均值，并给出该损失对混合频谱（直连路径）与校准频谱（穿过闭式求解的隐式微分）的实坐标复数梯度，解析梯度经中心有限差分核对（误差约 `1e-10`）；
- `Endpoint` 持有本地频谱，只上传 `(F,M,M)` 协方差和 `(F,M)` 伴随向量等定长统计；`partition_endpoints` 支持 contiguous/interleaved/random 三种分帧归属，三种分区与集中训练的损失、权重、拼装本地梯度一致（误差约 `1e-15`）；
- `CommLog` 计量交换量：`F、M、K` 固定时，帧数从 12/6 增到 384/128，交换标量单元数不变。

`python3 -B beam_example.py` 打印完整 JSON 校验报告（全部检查通过时退出码为 0）；`tests/test_beamforming.py` 含 19 个 unittest 用例。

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
| `beam_distributed` | 分布式校准帧学复数波束权 | 单位响应、重建 MSE、梯度有限差分、三种分区等价与交换量不随帧数增长 |

使用 Python 浮点数与进程内储存。布局诊断支持共享区间分析。易混淆的重叠目标会被拒绝，不能直接调用 BLAS 或设备内核。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
