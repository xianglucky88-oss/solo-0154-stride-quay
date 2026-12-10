# 分片转置卷积训练 · 交付索引

本目录原有 `stridequay/` 项目未改动（其十条工作流仍可 `python3 -B example.py` 复跑）。
针对“独立片块完成转置卷积训练并与 PyTorch 双精度整图参考对齐”的任务，
完整实现与可复跑对照结果在 **`patch_sr/`**，一键入口：

```sh
bash /workspace/run_patch_sr_verify.sh
```

环境已就绪：`/workspace/.venv`（Python 3.11.2 + torch 2.7.1+cpu aarch64 + numpy）。
重建环境见 `patch_sr/setup_env.sh`。

## 结论（本轮实测）

- 全量矩阵 **103/103 变体通过**（5 个含非对称核、非单位步长、非零填充的用例；
  覆盖单块基线、两种额外切法、sorted/reverse/固定种子乱序、防护切片/NHWC/核偏移
  等视图布局）。
- 全部元素满足 `|Δ| ≤ 1e-8` 或 `|Δ|/|ref| ≤ 1e-6`；全局最大绝对误差：
  预测 `8.88e-16`、输入梯度 `4.16e-17`、共享核梯度 `2.78e-17`、损失 `4.44e-16`。
- 单块基线预测与 PyTorch 整图 `ConvTranspose2d` 逐位相同。
- 稀疏标注用例证明：仅一个输出片块有标注时，几何上受其影响的两个输入端收到
  非零本地梯度、其余端为零；无标注输出片块仍有完整预测且逐片对齐。

## 从哪里看结果

1. `patch_sr/results/report.md` — 完整中文对照报告（用例、103 变体误差表、
   每个输出/输入端片块核对、分阶段诊断、不变性）。
2. `patch_sr/results/report.json` / `summary.csv` — 机器可读全量结果。
3. `patch_sr/results/prediction_positions.csv`、
   `input_gradient_positions.csv`、`kernel_gradient_positions.csv` —
   按原图坐标的逐元素对照（共约 1.9 万行，全部过门限）。
4. `patch_sr/results/artifacts/<case>__headline.pt` — 完整张量包，可用
   `patch_sr/position_check.py` 按坐标查询，或 `patch_sr/reproduce.py` 复跑。
5. `patch_sr/results/failures/` — 超差时自动生成的可复现偏差包（本轮无超差，目录为空）。

详细设计、路由数学、协议与复现/诊断命令见 **`patch_sr/README.md`**。
