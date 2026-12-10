# Stride Quay 批相干度分片训练 — 验收证据

- 生成时间(UTC): 2026-12-10T10:25:55.389063+00:00  Python 3.11.2
- 结论: **全部检查通过** (23/23)
- 场景: 3 条记录, 长度 [256, 300, 200], fs=1000.0 Hz, N=64, stride=16, 目标频点 bin=[4, 8, 12, 16, 24, 32]
- 实验方功率下限(单边 PSD, 动态选取以制造混合门控): `0.000147845547517`; 本批有效目标 bin=[8, 12, 16, 24]
- 整段参考损失 L=0.0476647616487
- 参考相干度 C=[0.015945, 0.980313, 0.712947, 0.982709, 0.013202, 0.064188]
- 有效窗总数(两路完整): 37

## 1. 检查项

| 检查 | 结果 | 关键数值 |
| --- | --- | --- |
| baseline_ten_workflows | PASS |  |
| independent_reference_math | PASS | coherence_max_abs=0 |
| invariance_shard_tiles | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| invariance_arrival_order | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| invariance_readable_views | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| invariance_fixed_cuts | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| invariance_cross_variant | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| fragments_not_mutated | PASS |  |
| read_audit_only_window_positions | PASS | total_reads=4736; expected_reads=4736 |
| end_gradient_delivery_coordinates | PASS |  |
| unused_sample_gradients_exactly_zero | PASS | outside_positions=40; violations=0 |
| no_valid_frequency_zero_loss_and_grad | PASS |  |
| no_complete_window_zero_output | PASS |  |
| gap_cross_seam_invariance | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| gap_window_inclusion_rules | PASS |  |
| gradient_finite_difference_all_samples | PASS | max_abs_error_default=8.75e-12; max_abs_error_alt_modes=3.25e-12 |
| invariance_weighting_record_equal | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| invariance_weighting_per_record_mse | PASS | loss_abs_error=0; loss_rel_error=0; grad_max_abs=0; grad_max_rel=0; coherence_max_abs=0 |
| diagnosis_A_localizes_window_stage | PASS |  |
| diagnosis_B_localizes_frequency_stage | PASS | max_coh_abs=0.000313 |
| diagnosis_B2_floor_convention_observed | PASS | max_coh_abs=0 |
| diagnosis_C_localizes_gradient_stage | PASS | grad_max_abs=0.00475; grad_max_rel=1.97; spurious=6; lost=1041 |
| no_bulk_copy_or_reconstruction_in_engine | PASS |  |

## 2. 分片/顺序/视图不变量（对整段参考）

| 表示 | 损失绝对误差 | 损失相对误差 | 梯度最大绝对误差 | 梯度最大相对误差 | 梯度不一致坐标 |
| --- | --- | --- | --- | --- | --- |
| shard_tiles_contiguous | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| arrival_shuffled | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| mixed_tensor_views | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| fixed_cuts_strided | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| r3_vs_r1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |

## 3. 三阶段差异定位（真实跑出来的错误基线）

### A. 只看传入单个片段视图的旧滑窗（窗是否纳入）

- 首个分歧阶段: **window_inclusion**; 损失 ref=0.0476647616487 cand=0.046027275278 (abs=1.637e-03, rel=3.435e-02)
- 窗阶段: window sets differ: 11 missing, 0 extra (ref=37, cand=26)
- 频点阶段: skipped: window set already differs
- 梯度阶段: skipped: earlier stage failed
- 处置含义: 差异首先出在窗是否纳入：以每条记录给定的窗格原点为唯一候选计划，按 (记录, 通道, 原采样位置) 经片段覆盖索引只读解析窗口；跨片段接缝的窗要拼齐各段只读样本，两路在原记录内都完整才纳入，缺采窗口剔除，且窗绝不跨记录凑。修正点在分片规划/覆盖路由层；此时谱口径与梯度公式无需改动，调学习率或改 PSD 归一都不能消除损失差。

### B1. 去均值/去趋势的频点口径（频点结果）

- 首个分歧阶段: **frequency_results**; 损失 ref=0.0476647616487 cand=0.0476774600967 (abs=1.270e-05, rel=2.663e-04)
- 窗阶段: identical canonical window set (37 windows)
- 频点阶段: max |dC|=3.133e-04 at bin 4; PSD drift (1.966e-06/2.921e-06)
- 梯度阶段: skipped: frequency results already differ
- 处置含义: 窗集合已一致，差异首先出在频点结果：核对 Welch 口径——保留直流、不去趋势；窗权重能量按 fs*sum(w^2) 归一；单边 PSD 在 DC/Nyquist 因子为 1、其余频点因子为 2；先对窗口周期图等权平均再计算 |Sxy|^2/(Sxx*Syy)；功率下限作用于单边 PSD 且两路严格高于下限才交付。修正点在谱计算/门控；若只对齐损失标量而不逐频点比对，会掩盖门控频点集合的差异。

### B2. 功率下限按双边 PSD 计（频点门控）

- 首个分歧阶段: **frequency_results**; 损失 ref=0.0476647616487 cand=0.0257420792404 (abs=2.192e-02, rel=4.599e-01)
- 窗阶段: identical canonical window set (37 windows)
- 频点阶段: floor mask differs ref=[8, 12, 16, 24] cand=[8, 12, 16]
- 梯度阶段: skipped: frequency results already differ
- 处置含义: 窗集合已一致，差异首先出在频点结果：核对 Welch 口径——保留直流、不去趋势；窗权重能量按 fs*sum(w^2) 归一；单边 PSD 在 DC/Nyquist 因子为 1、其余频点因子为 2；先对窗口周期图等权平均再计算 |Sxy|^2/(Sxx*Syy)；功率下限作用于单边 PSD 且两路严格高于下限才交付。修正点在谱计算/门控；若只对齐损失标量而不逐频点比对，会掩盖门控频点集合的差异。

### C. 梯度用片段局部下标、漏加原位置偏移（梯度归属）

- 首个分歧阶段: **gradient_attribution**; 损失 ref=0.0476647616487 cand=0.0476647616487 (abs=0.000e+00, rel=0.000e+00)
- 窗阶段: identical canonical window set (37 windows)
- 频点阶段: coherence/PSD/mask agree at 6 targets (max |dC|=0.00e+00)
- 梯度阶段: 1437 coordinates exceed tol (max_abs=4.754e-03, max_rel=1.968e+00); spurious zeros/nonzeros=6/1041
- 处置含义: 前向损失与频点结果已一致，差异首先出在梯度的采样归属：梯度必须按 (记录, 通道, 原采样位置) 散射，片段局部下标要加 fragment.offset，重叠窗对同一位置的贡献要累加，未被任何有效窗覆盖的位置严格为零，并按端/片段回填对齐的局部梯度。此阶段错误时校验损失可能完全相同，训练却在错误的采样上更新，因此必须用坐标级梯度比对和零梯度检查才能发现。

## 4. 独立参考与梯度校验

- 独立暴力 Welch 与库内核相干度最大差: 0.000e+00; 损失差: 0.000e+00
- 全样本中心差分梯度最大误差(默认口径): 8.749e-12 (192 坐标, eps=1e-05); 另两种权重模式: 3.249e-12
- 只读审计: 4736 次单点读取 vs 期望 4736（=2·N·有效窗），取值不符 0 次。

> 阈值口径: 损失绝对或相对误差 ≤ 1e-8；梯度绝对或相对误差 ≤ 1e-6。
