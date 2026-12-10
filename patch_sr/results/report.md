# 分片转置卷积训练 · 双精度整图对照报告

- 生成时间：2026-12-10T06:12:35+00:00
- 环境：Python 3.11.2；PyTorch 2.7.1+cpu；NumPy 2.2.6；aarch64；线程 10
- 语义：`ConvTranspose2d` 二维单组，给定 stride/padding，bias=None，dilation=1，output_padding=0；全部数据 float64
- 门限（逐元素 OR）：绝对误差 ≤ 1e-8 **或** 相对误差 ≤ 1e-6
- 变体总数：103；通过：103；失败：0；总体结论：**全部通过 ✅**

## 1. 用例与整图参考

| 用例 | 批次/通道 | 核 | 步长 | 填充 | 输入 H×W | 输出 H×W | 标注像素(K) | 参考 MSE | 接缝单元(≥2片块) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case1_asym_sr | N=2 3→3 | 3×5 | 2×3 | 1×2 | 7×9 | 13×25 | 1294 | 1.204123506 | 94 |
| case2_heavy_overlap | N=2 2→4 | 5×4 | 1×2 | 2×1 | 5×6 | 5×12 | 374 | 1.816331246 | 60 |
| case3_batch_wider | N=4 4→6 | 4×2 | 2×2 | 1×1 | 10×12 | 20×22 | 9090 | 1.354532103 | 132 |
| case4_stride_gaps | N=3 2→3 | 2×3 | 3×2 | 1×2 | 4×5 | 9×7 | 362 | 1.181641012 | 14 |
| case5_sparse_label_routing | N=2 3→3 | 3×5 | 2×3 | 1×2 | 7×9 | 13×25 | 468 | 1.507196191 | 94 |

每个用例都包含无标注输出片块（预测仍完整给出）与掩码片块；`case5_sparse_label_routing` 只标注一个输出片块，用于证明其他片块上的标注仍会沿路由影响多个输入端的本地梯度与共享核梯度。

## 2. 全部变体逐项对照（预测 / 输入梯度 / 核梯度 / 损失）

误差列格式为 `max|Δ| / max rel / 超门限元素数`。

| 用例 | 变体 | 切法(入/出片数) | 顺序·种子 | 输入布局·核布局 | 预测误差 | 输入梯度误差 | 核梯度误差 | 损失 abs/rel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case1_asym_sr | **single_block** | 1/1 (1路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.17e-14 bad=0 | abs=3.47e-18 rel=7.54e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__sorted_contig | 4/6 (12路由) | sorted(0) | contiguous / kernel_contiguous | abs=2.22e-16 rel=8.01e-16 bad=0 | abs=1.73e-18 rel=4.95e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__shuffle_s101_contig | 4/6 (12路由) | shuffle(101) | contiguous / kernel_contiguous | abs=2.22e-16 rel=8.01e-16 bad=0 | abs=1.73e-18 rel=4.95e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__reverse_contig | 4/6 (12路由) | reverse(0) | contiguous / kernel_contiguous | abs=2.22e-16 rel=8.01e-16 bad=0 | abs=1.73e-18 rel=4.95e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__shuffle_guard_view | 4/6 (12路由) | shuffle(108) | guard_view / kernel_contiguous | abs=2.22e-16 rel=8.01e-16 bad=0 | abs=1.73e-18 rel=4.95e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__shuffle_nhwc_view | 4/6 (12路由) | shuffle(114) | nhwc_view / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=6.94e-18 rel=2.52e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__sorted_kernel_tapguard | 4/6 (12路由) | sorted(0) | contiguous / kernel_tap_guard | abs=2.22e-16 rel=8.01e-16 bad=0 | abs=1.73e-18 rel=4.95e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | default__shuffle_both_views | 4/6 (12路由) | shuffle(122) | nhwc_view / kernel_permuted | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=6.94e-18 rel=2.52e-14 bad=0 | abs=6.94e-18 rel=9.05e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__sorted_contig | 9/12 (30路由) | sorted(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=1.73e-18 rel=2.77e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__shuffle_s101_contig | 9/12 (30路由) | shuffle(101) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=2.60e-18 rel=2.77e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__reverse_contig | 9/12 (30路由) | reverse(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=1.73e-18 rel=4.95e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__shuffle_guard_view | 9/12 (30路由) | shuffle(108) | guard_view / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=2.60e-18 rel=2.77e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__shuffle_nhwc_view | 9/12 (30路由) | shuffle(114) | nhwc_view / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=6.94e-18 rel=3.24e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__sorted_kernel_tapguard | 9/12 (30路由) | sorted(0) | contiguous / kernel_tap_guard | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=1.73e-18 rel=2.77e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | fine_3x3_in_3x4_out__shuffle_both_views | 9/12 (30路由) | shuffle(122) | nhwc_view / kernel_permuted | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=6.94e-18 rel=3.24e-14 bad=0 | abs=6.94e-18 rel=1.28e-14 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__sorted_contig | 4/6 (12路由) | sorted(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.57e-15 bad=0 | abs=1.73e-18 rel=5.17e-14 bad=0 | abs=6.94e-18 rel=5.10e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__shuffle_s101_contig | 4/6 (12路由) | shuffle(101) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.57e-15 bad=0 | abs=1.73e-18 rel=5.17e-14 bad=0 | abs=6.94e-18 rel=5.10e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__reverse_contig | 4/6 (12路由) | reverse(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.57e-15 bad=0 | abs=1.73e-18 rel=5.17e-14 bad=0 | abs=6.94e-18 rel=5.10e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__shuffle_guard_view | 4/6 (12路由) | shuffle(108) | guard_view / kernel_contiguous | abs=4.44e-16 rel=3.57e-15 bad=0 | abs=1.73e-18 rel=5.17e-14 bad=0 | abs=6.94e-18 rel=5.10e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__shuffle_nhwc_view | 4/6 (12路由) | shuffle(114) | nhwc_view / kernel_contiguous | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=6.94e-18 rel=3.24e-14 bad=0 | abs=6.94e-18 rel=7.65e-15 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__sorted_kernel_tapguard | 4/6 (12路由) | sorted(0) | contiguous / kernel_tap_guard | abs=4.44e-16 rel=3.57e-15 bad=0 | abs=1.73e-18 rel=5.17e-14 bad=0 | abs=6.94e-18 rel=5.10e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case1_asym_sr | coarse_2x2_in_2x3_out__shuffle_both_views | 4/6 (12路由) | shuffle(122) | nhwc_view / kernel_permuted | abs=4.44e-16 rel=3.39e-14 bad=0 | abs=6.94e-18 rel=3.24e-14 bad=0 | abs=6.94e-18 rel=7.65e-15 bad=0 | 2.2e-16/1.8e-16 | ✅ |
| case2_heavy_over | **single_block** | 1/1 (1路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.78e-17 rel=3.25e-15 bad=0 | abs=2.78e-17 rel=8.86e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__sorted_contig | 4/6 (16路由) | sorted(0) | contiguous / kernel_contiguous | abs=8.88e-16 rel=1.98e-14 bad=0 | abs=2.78e-17 rel=4.65e-15 bad=0 | abs=2.08e-17 rel=3.77e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__shuffle_s202_contig | 4/6 (16路由) | shuffle(202) | contiguous / kernel_contiguous | abs=8.88e-16 rel=1.98e-14 bad=0 | abs=2.78e-17 rel=4.68e-15 bad=0 | abs=2.08e-17 rel=3.32e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__reverse_contig | 4/6 (16路由) | reverse(0) | contiguous / kernel_contiguous | abs=8.88e-16 rel=1.98e-14 bad=0 | abs=2.78e-17 rel=4.68e-15 bad=0 | abs=2.08e-17 rel=3.32e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__shuffle_guard_view | 4/6 (16路由) | shuffle(209) | guard_view / kernel_contiguous | abs=8.88e-16 rel=1.98e-14 bad=0 | abs=2.78e-17 rel=4.65e-15 bad=0 | abs=2.08e-17 rel=3.77e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__shuffle_nhwc_view | 4/6 (16路由) | shuffle(215) | nhwc_view / kernel_contiguous | abs=8.88e-16 rel=2.11e-14 bad=0 | abs=4.16e-17 rel=1.28e-14 bad=0 | abs=2.08e-17 rel=3.55e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__sorted_kernel_tapguard | 4/6 (16路由) | sorted(0) | contiguous / kernel_tap_guard | abs=8.88e-16 rel=1.98e-14 bad=0 | abs=2.78e-17 rel=4.65e-15 bad=0 | abs=2.08e-17 rel=3.77e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | default__shuffle_both_views | 4/6 (16路由) | shuffle(223) | nhwc_view / kernel_permuted | abs=8.88e-16 rel=2.11e-14 bad=0 | abs=4.16e-17 rel=1.28e-14 bad=0 | abs=2.08e-17 rel=3.55e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__sorted_contig | 9/4 (18路由) | sorted(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.96e-14 bad=0 | abs=2.78e-17 rel=3.28e-15 bad=0 | abs=2.78e-17 rel=4.32e-14 bad=0 | 4.4e-16/2.4e-16 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__shuffle_s202_contig | 9/4 (18路由) | shuffle(202) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.96e-14 bad=0 | abs=2.78e-17 rel=4.93e-15 bad=0 | abs=2.78e-17 rel=4.10e-14 bad=0 | 4.4e-16/2.4e-16 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__reverse_contig | 9/4 (18路由) | reverse(0) | contiguous / kernel_contiguous | abs=5.55e-16 rel=6.57e-15 bad=0 | abs=2.78e-17 rel=5.29e-15 bad=0 | abs=2.78e-17 rel=3.88e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__shuffle_guard_view | 9/4 (18路由) | shuffle(209) | guard_view / kernel_contiguous | abs=5.55e-16 rel=6.57e-15 bad=0 | abs=2.78e-17 rel=4.78e-15 bad=0 | abs=1.56e-17 rel=4.32e-14 bad=0 | 4.4e-16/2.4e-16 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__shuffle_nhwc_view | 9/4 (18路由) | shuffle(215) | nhwc_view / kernel_contiguous | abs=6.66e-16 rel=3.96e-14 bad=0 | abs=2.78e-17 rel=1.36e-14 bad=0 | abs=2.08e-17 rel=4.54e-14 bad=0 | 2.2e-16/1.2e-16 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__sorted_kernel_tapguard | 9/4 (18路由) | sorted(0) | contiguous / kernel_tap_guard | abs=4.44e-16 rel=3.96e-14 bad=0 | abs=2.78e-17 rel=3.28e-15 bad=0 | abs=2.78e-17 rel=4.32e-14 bad=0 | 4.4e-16/2.4e-16 | ✅ |
| case2_heavy_over | irreg_3x2_in_1x4_out__shuffle_both_views | 9/4 (18路由) | shuffle(223) | nhwc_view / kernel_permuted | abs=6.66e-16 rel=3.96e-14 bad=0 | abs=2.78e-17 rel=1.36e-14 bad=0 | abs=2.08e-17 rel=4.76e-14 bad=0 | 4.4e-16/2.4e-16 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__sorted_contig | 9/6 (28路由) | sorted(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.17e-14 bad=0 | abs=2.78e-17 rel=1.12e-14 bad=0 | abs=2.78e-17 rel=2.44e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__shuffle_s202_contig | 9/6 (28路由) | shuffle(202) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.17e-14 bad=0 | abs=2.78e-17 rel=9.56e-15 bad=0 | abs=2.08e-17 rel=2.44e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__reverse_contig | 9/6 (28路由) | reverse(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=3.96e-14 bad=0 | abs=2.78e-17 rel=9.56e-15 bad=0 | abs=2.08e-17 rel=1.55e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__shuffle_guard_view | 9/6 (28路由) | shuffle(209) | guard_view / kernel_contiguous | abs=4.44e-16 rel=3.17e-14 bad=0 | abs=2.78e-17 rel=9.56e-15 bad=0 | abs=2.78e-17 rel=2.44e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__shuffle_nhwc_view | 9/6 (28路由) | shuffle(215) | nhwc_view / kernel_contiguous | abs=4.44e-16 rel=3.96e-14 bad=0 | abs=4.16e-17 rel=8.21e-15 bad=0 | abs=2.08e-17 rel=2.66e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__sorted_kernel_tapguard | 9/6 (28路由) | sorted(0) | contiguous / kernel_tap_guard | abs=4.44e-16 rel=3.17e-14 bad=0 | abs=2.78e-17 rel=1.12e-14 bad=0 | abs=2.78e-17 rel=2.44e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case2_heavy_over | fine_2x3_in_3x2_out__shuffle_both_views | 9/6 (28路由) | shuffle(223) | nhwc_view / kernel_permuted | abs=8.88e-16 rel=1.84e-14 bad=0 | abs=4.16e-17 rel=8.21e-15 bad=0 | abs=2.08e-17 rel=1.99e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | **single_block** | 1/1 (1路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=3.47e-18 rel=1.10e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__sorted_contig | 6/9 (28路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__shuffle_s303_contig | 6/9 (28路由) | shuffle(303) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__reverse_contig | 6/9 (28路由) | reverse(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__shuffle_guard_view | 6/9 (28路由) | shuffle(310) | guard_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__shuffle_nhwc_view | 6/9 (28路由) | shuffle(316) | nhwc_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.88e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__sorted_kernel_tapguard | 6/9 (28路由) | sorted(0) | contiguous / kernel_tap_guard | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | default__shuffle_both_views | 6/9 (28路由) | shuffle(324) | nhwc_view / kernel_permuted | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.88e-14 bad=0 | abs=6.94e-18 rel=3.86e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__sorted_contig | 6/8 (24路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__shuffle_s303_contig | 6/8 (24路由) | shuffle(303) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__reverse_contig | 6/8 (24路由) | reverse(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__shuffle_guard_view | 6/8 (24路由) | shuffle(310) | guard_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__shuffle_nhwc_view | 6/8 (24路由) | shuffle(316) | nhwc_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.88e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__sorted_kernel_tapguard | 6/8 (24路由) | sorted(0) | contiguous / kernel_tap_guard | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | 3x2_in_4x2_out__shuffle_both_views | 6/8 (24路由) | shuffle(324) | nhwc_view / kernel_permuted | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.88e-14 bad=0 | abs=6.94e-18 rel=6.82e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__sorted_contig | 16/8 (30路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__shuffle_s303_contig | 16/8 (30路由) | shuffle(303) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__reverse_contig | 16/8 (30路由) | reverse(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__shuffle_guard_view | 16/8 (30路由) | shuffle(310) | guard_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__shuffle_nhwc_view | 16/8 (30路由) | shuffle(316) | nhwc_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.88e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__sorted_kernel_tapguard | 16/8 (30路由) | sorted(0) | contiguous / kernel_tap_guard | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=4.34e-19 rel=1.31e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case3_batch_wide | fine_4x3_in_2x3_out__shuffle_both_views | 16/8 (30路由) | shuffle(324) | nhwc_view / kernel_permuted | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.73e-18 rel=5.88e-14 bad=0 | abs=1.04e-17 rel=3.72e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | **single_block** | 1/1 (1路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__sorted_contig | 4/4 (6路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__shuffle_s404_contig | 4/4 (6路由) | shuffle(404) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__reverse_contig | 4/4 (6路由) | reverse(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__shuffle_guard_view | 4/4 (6路由) | shuffle(411) | guard_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__shuffle_nhwc_view | 4/4 (6路由) | shuffle(417) | nhwc_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=1.63e-14 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__sorted_kernel_tapguard | 4/4 (6路由) | sorted(0) | contiguous / kernel_tap_guard | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | default__shuffle_both_views | 4/4 (6路由) | shuffle(425) | nhwc_view / kernel_permuted | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=1.63e-14 bad=0 | abs=6.94e-18 rel=2.36e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__sorted_contig | 1/2 (2路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__shuffle_s404_contig | 1/2 (2路由) | shuffle(404) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__reverse_contig | 1/2 (2路由) | reverse(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__shuffle_guard_view | 1/2 (2路由) | shuffle(411) | guard_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__shuffle_nhwc_view | 1/2 (2路由) | shuffle(417) | nhwc_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=1.63e-14 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__sorted_kernel_tapguard | 1/2 (2路由) | sorted(0) | contiguous / kernel_tap_guard | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | single_in_2x2_out__shuffle_both_views | 1/2 (2路由) | shuffle(425) | nhwc_view / kernel_permuted | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=1.63e-14 bad=0 | abs=3.47e-18 rel=1.46e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__sorted_contig | 9/6 (16路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__shuffle_s404_contig | 9/6 (16路由) | shuffle(404) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__reverse_contig | 9/6 (16路由) | reverse(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__shuffle_guard_view | 9/6 (16路由) | shuffle(411) | guard_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__shuffle_nhwc_view | 9/6 (16路由) | shuffle(417) | nhwc_view / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=1.63e-14 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__sorted_kernel_tapguard | 9/6 (16路由) | sorted(0) | contiguous / kernel_tap_guard | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=5.44e-15 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case4_stride_gap | 2x3_in_3x2_out__shuffle_both_views | 9/6 (16路由) | shuffle(425) | nhwc_view / kernel_permuted | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=2.60e-18 rel=1.63e-14 bad=0 | abs=6.94e-18 rel=2.31e-15 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case5_sparse_lab | **single_block** | 1/1 (1路由) | sorted(0) | contiguous / kernel_contiguous | abs=0.00e+00 rel=0.00e+00 bad=0 | abs=1.04e-17 rel=1.80e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 0.0e+00/0.0e+00 | ✅ |
| case5_sparse_lab | default__sorted_contig | 4/4 (9路由) | sorted(0) | contiguous / kernel_contiguous | abs=2.22e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=1.25e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | default__shuffle_s505_contig | 4/4 (9路由) | shuffle(505) | contiguous / kernel_contiguous | abs=2.22e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=1.25e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | default__reverse_contig | 4/4 (9路由) | reverse(0) | contiguous / kernel_contiguous | abs=2.22e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=1.25e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | default__shuffle_guard_view | 4/4 (9路由) | shuffle(512) | guard_view / kernel_contiguous | abs=2.22e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=1.25e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | default__shuffle_nhwc_view | 4/4 (9路由) | shuffle(518) | nhwc_view / kernel_contiguous | abs=8.88e-16 rel=3.35e-14 bad=0 | abs=1.73e-17 rel=2.80e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | default__sorted_kernel_tapguard | 4/4 (9路由) | sorted(0) | contiguous / kernel_tap_guard | abs=2.22e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=1.25e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | default__shuffle_both_views | 4/4 (9路由) | shuffle(526) | nhwc_view / kernel_permuted | abs=8.88e-16 rel=3.35e-14 bad=0 | abs=1.73e-17 rel=2.80e-15 bad=0 | abs=1.39e-17 rel=1.05e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__sorted_contig | 9/9 (25路由) | sorted(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=2.08e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__shuffle_s505_contig | 9/9 (25路由) | shuffle(505) | contiguous / kernel_contiguous | abs=4.44e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=2.08e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__reverse_contig | 9/9 (25路由) | reverse(0) | contiguous / kernel_contiguous | abs=4.44e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=1.80e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__shuffle_guard_view | 9/9 (25路由) | shuffle(512) | guard_view / kernel_contiguous | abs=4.44e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=2.08e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__shuffle_nhwc_view | 9/9 (25路由) | shuffle(518) | nhwc_view / kernel_contiguous | abs=4.44e-16 rel=3.35e-14 bad=0 | abs=1.73e-17 rel=3.20e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__sorted_kernel_tapguard | 9/9 (25路由) | sorted(0) | contiguous / kernel_tap_guard | abs=4.44e-16 rel=9.55e-15 bad=0 | abs=1.04e-17 rel=2.08e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |
| case5_sparse_lab | fine_3x3_in_2x3_out__shuffle_both_views | 9/9 (25路由) | shuffle(526) | nhwc_view / kernel_permuted | abs=4.44e-16 rel=3.35e-14 bad=0 | abs=1.73e-17 rel=3.20e-15 bad=0 | abs=2.78e-17 rel=1.24e-14 bad=0 | 4.4e-16/2.9e-16 | ✅ |

## 3. 切法 / 顺序 / 布局不变性（同用例默认切法下变体间最大差）

| 用例 | 比较的变体数 | 预测最大相互差 | 输入梯度最大相互差 | 核梯度最大相互差 |
| --- | --- | --- | --- | --- |
| case1_asym_sr | 7 | 4.441e-16 | 5.204e-18 | 3.469e-18 |
| case2_heavy_overlap | 7 | 4.441e-16 | 5.551e-17 | 1.388e-17 |
| case3_batch_wider | 7 | 0.000e+00 | 1.735e-18 | 0.000e+00 |
| case4_stride_gaps | 7 | 0.000e+00 | 2.602e-18 | 0.000e+00 |
| case5_sparse_label_routing | 7 | 8.882e-16 | 1.041e-17 | 6.939e-18 |

这些相互差与各自对整图参考的误差同量级（float64 求和顺序差异），且全部变体同时满足对参考的 OR 门限。

## 4. 各工作端片块核对（每个用例的头条变体：默认切法 + 乱序 + 双视图布局）

### case1_asym_sr — 变体 `default__shuffle_both_views`

输出端（每个输出片块都有完整预测；标注状态标明该片是否持有标注/掩码）：

| 输出端 tid | 原图坐标 [r0,r1)x[c0,c1) | 标注状态 | 入路由数 | 接缝>=2片块单元 | 预测 maxAbs | 预测 maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | [0,5)x[0,7) | 全标注 | 1 | 0 | 2.22e-16 | 7.25e-16 | ✅ |
| 1 | [0,5)x[7,16) | 局部掩码 | 2 | 10 | 4.44e-16 | 8.01e-16 | ✅ |
| 2 | [0,5)x[16,25) | 全标注 | 1 | 0 | 2.22e-16 | 3.41e-15 | ✅ |
| 3 | [5,13)x[0,7) | 局部掩码 | 2 | 7 | 2.22e-16 | 1.09e-15 | ✅ |
| 4 | [5,13)x[7,16) | 全标注 | 4 | 23 | 2.22e-16 | 3.57e-15 | ✅ |
| 5 | [5,13)x[16,25) | 无标注 | 2 | 9 | 4.44e-16 | 3.39e-14 | ✅ |

输入端（本地梯度按原图位置交回；核梯度贡献范数为该端对共享核的部分梯度）：

| 输入端 tid | 原图原点 (r0,c0) | 片块形状 | 本地梯度范数 | 核梯度贡献范数 | gx maxAbs | gx maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | (0,0) | (2, 3, 3, 4) | 4.3013e-02 | 4.9632e-02 | 3.47e-18 | 2.52e-14 | ✅ |
| 1 | (0,4) | (2, 3, 3, 5) | 4.8979e-02 | 6.1226e-02 | 5.20e-18 | 1.60e-14 | ✅ |
| 2 | (3,0) | (2, 3, 4, 4) | 4.0143e-02 | 5.0069e-02 | 6.94e-18 | 1.62e-14 | ✅ |
| 3 | (3,4) | (2, 3, 4, 5) | 3.6754e-02 | 3.6394e-02 | 3.47e-18 | 1.18e-14 | ✅ |

### case2_heavy_overlap — 变体 `default__shuffle_both_views`

输出端（每个输出片块都有完整预测；标注状态标明该片是否持有标注/掩码）：

| 输出端 tid | 原图坐标 [r0,r1)x[c0,c1) | 标注状态 | 入路由数 | 接缝>=2片块单元 | 预测 maxAbs | 预测 maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | [0,2)x[0,4) | 全标注 | 2 | 8 | 4.44e-16 | 1.98e-14 | ✅ |
| 1 | [0,2)x[4,8) | 全标注 | 4 | 8 | 4.44e-16 | 1.23e-15 | ✅ |
| 2 | [0,2)x[8,12) | 无标注 | 2 | 8 | 2.22e-16 | 4.61e-15 | ✅ |
| 3 | [2,5)x[0,4) | 局部掩码 | 2 | 8 | 4.44e-16 | 1.82e-14 | ✅ |
| 4 | [2,5)x[4,8) | 全标注 | 4 | 10 | 8.88e-16 | 3.66e-15 | ✅ |
| 5 | [2,5)x[8,12) | 全标注 | 2 | 8 | 2.22e-16 | 2.11e-14 | ✅ |

输入端（本地梯度按原图位置交回；核梯度贡献范数为该端对共享核的部分梯度）：

| 输入端 tid | 原图原点 (r0,c0) | 片块形状 | 本地梯度范数 | 核梯度贡献范数 | gx maxAbs | gx maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | (0,0) | (2, 2, 2, 3) | 1.3234e-01 | 1.6041e-01 | 2.08e-17 | 2.79e-15 | ✅ |
| 1 | (0,3) | (2, 2, 2, 3) | 9.8561e-02 | 1.2830e-01 | 1.39e-17 | 6.12e-15 | ✅ |
| 2 | (2,0) | (2, 2, 3, 3) | 1.9934e-01 | 2.6506e-01 | 4.16e-17 | 1.28e-14 | ✅ |
| 3 | (2,3) | (2, 2, 3, 3) | 1.5243e-01 | 2.0043e-01 | 2.78e-17 | 9.79e-15 | ✅ |

### case3_batch_wider — 变体 `default__shuffle_both_views`

输出端（每个输出片块都有完整预测；标注状态标明该片是否持有标注/掩码）：

| 输出端 tid | 原图坐标 [r0,r1)x[c0,c1) | 标注状态 | 入路由数 | 接缝>=2片块单元 | 预测 maxAbs | 预测 maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | [0,6)x[0,7) | 全标注 | 2 | 7 | 0.00e+00 | 0.00e+00 | ✅ |
| 1 | [0,6)x[7,15) | 全标注 | 4 | 8 | 0.00e+00 | 0.00e+00 | ✅ |
| 2 | [0,6)x[15,22) | 全标注 | 2 | 7 | 0.00e+00 | 0.00e+00 | ✅ |
| 3 | [6,14)x[0,7) | 全标注 | 3 | 14 | 0.00e+00 | 0.00e+00 | ✅ |
| 4 | [6,14)x[7,15) | 局部掩码 | 6 | 16 | 0.00e+00 | 0.00e+00 | ✅ |
| 5 | [6,14)x[15,22) | 全标注 | 3 | 14 | 0.00e+00 | 0.00e+00 | ✅ |
| 6 | [14,20)x[0,7) | 全标注 | 2 | 7 | 0.00e+00 | 0.00e+00 | ✅ |
| 7 | [14,20)x[7,15) | 全标注 | 4 | 8 | 0.00e+00 | 0.00e+00 | ✅ |
| 8 | [14,20)x[15,22) | 无标注 | 2 | 7 | 0.00e+00 | 0.00e+00 | ✅ |

输入端（本地梯度按原图位置交回；核梯度贡献范数为该端对共享核的部分梯度）：

| 输入端 tid | 原图原点 (r0,c0) | 片块形状 | 本地梯度范数 | 核梯度贡献范数 | gx maxAbs | gx maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | (0,0) | (4, 4, 3, 5) | 1.4953e-02 | 2.4417e-02 | 1.30e-18 | 7.01e-15 | ✅ |
| 1 | (0,5) | (4, 4, 3, 7) | 1.7415e-02 | 3.0889e-02 | 1.73e-18 | 1.66e-14 | ✅ |
| 2 | (3,0) | (4, 4, 4, 5) | 1.7833e-02 | 3.3717e-02 | 1.73e-18 | 6.27e-15 | ✅ |
| 3 | (3,5) | (4, 4, 4, 7) | 2.0012e-02 | 4.1924e-02 | 8.67e-19 | 5.88e-14 | ✅ |
| 4 | (7,0) | (4, 4, 3, 5) | 1.3934e-02 | 2.3871e-02 | 8.67e-19 | 9.17e-15 | ✅ |
| 5 | (7,5) | (4, 4, 3, 7) | 1.1695e-02 | 1.8222e-02 | 8.67e-19 | 2.26e-14 | ✅ |

### case4_stride_gaps — 变体 `default__shuffle_both_views`

输出端（每个输出片块都有完整预测；标注状态标明该片是否持有标注/掩码）：

| 输出端 tid | 原图坐标 [r0,r1)x[c0,c1) | 标注状态 | 入路由数 | 接缝>=2片块单元 | 预测 maxAbs | 预测 maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | [0,4)x[0,3) | 局部掩码 | 2 | 4 | 0.00e+00 | 0.00e+00 | ✅ |
| 1 | [0,4)x[3,7) | 全标注 | 1 | 0 | 0.00e+00 | 0.00e+00 | ✅ |
| 2 | [4,9)x[0,3) | 全标注 | 2 | 4 | 0.00e+00 | 0.00e+00 | ✅ |
| 3 | [4,9)x[3,7) | 无标注 | 1 | 0 | 0.00e+00 | 0.00e+00 | ✅ |

输入端（本地梯度按原图位置交回；核梯度贡献范数为该端对共享核的部分梯度）：

| 输入端 tid | 原图原点 (r0,c0) | 片块形状 | 本地梯度范数 | 核梯度贡献范数 | gx maxAbs | gx maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | (0,0) | (3, 2, 2, 2) | 2.7214e-02 | 3.4426e-02 | 2.60e-18 | 1.63e-14 | ✅ |
| 1 | (0,2) | (3, 2, 2, 3) | 5.1974e-02 | 6.2325e-02 | 2.60e-18 | 1.57e-15 | ✅ |
| 2 | (2,0) | (3, 2, 2, 2) | 3.2707e-02 | 4.0480e-02 | 2.60e-18 | 7.10e-16 | ✅ |
| 3 | (2,2) | (3, 2, 2, 3) | 9.7691e-03 | 1.9299e-02 | 8.67e-19 | 3.11e-16 | ✅ |

### case5_sparse_label_routing — 变体 `default__shuffle_both_views`

输出端（每个输出片块都有完整预测；标注状态标明该片是否持有标注/掩码）：

| 输出端 tid | 原图坐标 [r0,r1)x[c0,c1) | 标注状态 | 入路由数 | 接缝>=2片块单元 | 预测 maxAbs | 预测 maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | [0,6)x[0,12) | 无标注 | 4 | 22 | 2.22e-16 | 9.55e-15 | ✅ |
| 1 | [0,6)x[12,25) | 全标注 | 2 | 13 | 2.22e-16 | 4.20e-15 | ✅ |
| 2 | [6,13)x[0,12) | 无标注 | 2 | 14 | 4.44e-16 | 3.35e-14 | ✅ |
| 3 | [6,13)x[12,25) | 无标注 | 1 | 0 | 8.88e-16 | 2.85e-15 | ✅ |

输入端（本地梯度按原图位置交回；核梯度贡献范数为该端对共享核的部分梯度）：

| 输入端 tid | 原图原点 (r0,c0) | 片块形状 | 本地梯度范数 | 核梯度贡献范数 | gx maxAbs | gx maxRel | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | (0,0) | (2, 3, 3, 4) | 0.0000e+00 | 0.0000e+00 | 0.00e+00 | 0.00e+00 | ✅ |
| 1 | (0,4) | (2, 3, 3, 5) | 1.5986e-01 | 2.5610e-01 | 1.73e-17 | 2.80e-15 | ✅ |
| 2 | (3,0) | (2, 3, 4, 4) | 0.0000e+00 | 0.0000e+00 | 0.00e+00 | 0.00e+00 | ✅ |
| 3 | (3,4) | (2, 3, 4, 5) | 3.5669e-02 | 5.4322e-02 | 3.47e-18 | 9.73e-16 | ✅ |

## 5. 偏差分阶段诊断（单块 → 分片/顺序/布局 → 损失/梯度）

每个用例取 `single_block` 探针与全部多变体的最大实测误差；若出现超差，`patch_sr.reproduce --bundle <失败包>` 会重跑原变体、单块基线与同切法 sorted+连续探针并给出分类结论。

| 用例 | 单块 pred/gx/gw/loss 的 maxAbs | 多分片最坏 pred | 最坏 gx | 最坏 gw | 最坏 lossAbs | 阶段结论 |
| --- | --- | --- | --- | --- | --- | --- |
| case1_asym_sr | 0.0e+00 / 1.7e-18 / 3.5e-18 / 0.0e+00 | 4.44e-16 | 6.94e-18 | 6.94e-18 | 2.22e-16 | 单块即机器精度对齐；随切法/到达顺序/视图布局变化后仍全部对齐；损失与两类梯度同量级对齐 |
| case2_heavy_overlap | 0.0e+00 / 2.8e-17 / 2.8e-17 / 0.0e+00 | 8.88e-16 | 4.16e-17 | 2.78e-17 | 4.44e-16 | 单块即机器精度对齐；随切法/到达顺序/视图布局变化后仍全部对齐；损失与两类梯度同量级对齐 |
| case3_batch_wider | 0.0e+00 / 4.3e-19 / 3.5e-18 / 0.0e+00 | 0.00e+00 | 1.73e-18 | 1.04e-17 | 0.00e+00 | 单块即机器精度对齐；随切法/到达顺序/视图布局变化后仍全部对齐；损失与两类梯度同量级对齐 |
| case4_stride_gaps | 0.0e+00 / 2.6e-18 / 3.5e-18 / 0.0e+00 | 0.00e+00 | 2.60e-18 | 6.94e-18 | 0.00e+00 | 单块即机器精度对齐；随切法/到达顺序/视图布局变化后仍全部对齐；损失与两类梯度同量级对齐 |
| case5_sparse_label_routing | 0.0e+00 / 1.0e-17 / 1.4e-17 / 0.0e+00 | 8.88e-16 | 1.73e-17 | 2.78e-17 | 4.44e-16 | 单块即机器精度对齐；随切法/到达顺序/视图布局变化后仍全部对齐；损失与两类梯度同量级对齐 |

## 6. 按原图位置核对

- 头条完整张量：`patch_sr/results/artifacts/<case_id>__headline.pt`，内含权威 `x0/w0/label/mask_full`、整图参考 `ref_pred/ref_grad_x/ref_grad_w`、分片拼装 `dist_pred/dist_grad_x/dist_grad_w` 与坐标分区。
- 逐坐标 CSV（可直接用表格工具核对，均为头条变体）：
  - `patch_sr/results/prediction_positions.csv`：按 `(n,c_out,y,x)` 的输出原图坐标核对预测；
  - `patch_sr/results/input_gradient_positions.csv`：按 `(n,c_in,y,x)` 的输入原图坐标核对各端本地梯度；
  - `patch_sr/results/kernel_gradient_positions.csv`：按 `(c_in,c_out,kH,kW)` 核对共享核梯度。
- 坐标查询命令：

```sh
.venv/bin/python -m patch_sr.position_check worst patch_sr/results/artifacts/case5_sparse_label_routing__headline.pt
.venv/bin/python -m patch_sr.position_check pred patch_sr/results/artifacts/case1_asym_sr__headline.pt --n 0 --c 0 --y 12 --x 20
.venv/bin/python -m patch_sr.position_check gx patch_sr/results/artifacts/case1_asym_sr__headline.pt --n 0 --c 0 --y 3 --x 4
.venv/bin/python -m patch_sr.position_check gw patch_sr/results/artifacts/case1_asym_sr__headline.pt --c0 0 --c1 0 --kH 1 --kW 2
```

## 7. 复跑

```sh
bash /workspace/run_patch_sr_verify.sh          # 语义自检 + 全量矩阵 + 报告/CSV
.venv/bin/python -m patch_sr.verify --quick     # 快速冒烟（输出到 results_quick/）
.venv/bin/python -m patch_sr.reproduce --artifact patch_sr/results/artifacts/case1_asym_sr__headline.pt
```

## 8. 超差用例

本轮全部 103 个变体均在门限内，未生成失败包。验证器在任何变体超差时会自动在 `patch_sr/results/failures/<case>__<variant>/` 固化上述复现包；`patch_sr.reproduce --bundle <目录>` 可随时重跑并给出分阶段诊断。
