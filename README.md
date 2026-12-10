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

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

## 批相干度分片训练与整段校验（coherence 子包）

在原有张量视图运行时之上新增 `stridequay.coherence`：两路拾振器的片段留在各端，按 `(记录, 通道, 原采样位置)` 只读路由跨片/重叠窗；窗集合以实验方给出的每条记录窗格原点为准，两路在原记录内都完整的窗才有效，不跨记录凑窗。口径为**保留直流、不去趋势的 Welch 幅平方相干度**：窗权重能量按 `fs·Σw²` 归一，单边 PSD 在 DC/Nyquist 因子为 1、其余频点因子为 2，先平均周期图再求 `|Sxy|²/(Sxx·Syy)`；功率下限按单边 PSD 且两路严格高于下限才交付该目标频点；批次损失为有效目标频点相干度对目标值的均方误差，反向梯度精确散射回原采样位置，未参与位置严格为零；无有效频点（或无有效窗）时损失与梯度均为零。

分片路径（`run_sharded_batch` + `FragmentSource`）与整段参考（`run_whole_reference` + `WholeRecordSource`）共用同一个 `run_coherence_batch` 内核，只换只读数据源；`diagnose_against_reference` 按“窗是否纳入 → 频点结果 → 梯度采样归属”三级定位首个分歧。

```sh
python3 -B verify_coherence.py            # 23 项检查 + 独立参考/有限差分/三阶段诊断，产出 artifacts/
python3 -B coherence_demo.py               # 最小端到端示例，打印 JSON
python3 -B -m unittest discover -s tests  # 快速回归
./run_verification.sh                      # 编译 + 十条原工作流 + 单测 + 全量验收 + demo
```

`artifacts/coherence_verification.json` 与 `artifacts/coherence_verification.md` 保存实测误差与诊断数值；交付结论与差异定位见 [COHERENCE_DELIVERY.md](COHERENCE_DELIVERY.md)。
