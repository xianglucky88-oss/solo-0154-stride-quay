# patch_sr — 独立片块上的转置卷积训练与双精度整图对照

把低分辨率输入片块与高分辨率标注片块按**各自独立的网格**分给不同工作端后，
本包用各端手上的片块完成一次完整的 `ConvTranspose2d` 训练步，并与一条独立的
双精度整图参考路径逐项对齐。已在本机（Linux aarch64 / Python 3.11.2 /
PyTorch 2.7.1+cpu）复跑：**5 个用例 × 103 个变体全部通过**，所有元素满足
`|Δ| ≤ 1e-8` 或 `|Δ|/|ref| ≤ 1e-6`；实测全局最大绝对误差：

| 对照量 | 全局 max\|Δ\|（103 变体） | 门限 |
| --- | --- | --- |
| 整图预测 | 8.88e-16 | 1e-8（或 rel 1e-6） |
| 按原图位置拼回的输入梯度 | 4.16e-17 | 同上 |
| 共享卷积核梯度 | 2.78e-17 | 同上 |
| 全批 MSE 损失 | 4.44e-16 | 同上 |

单块基线的预测与 PyTorch 整图算子**逐位相同**（max\|Δ\|=0），梯度在 1e-18 量级。

## 一键复跑

```sh
# 已存在 /workspace/.venv（CPU 版 torch 2.7.1 + numpy）时直接：
bash /workspace/run_patch_sr_verify.sh

# 或手动：
/workspace/.venv/bin/python -m patch_sr.semantics_check   # PyTorch 语义自检
/workspace/.venv/bin/python -m patch_sr.verify             # 全量矩阵（约 1~2 秒）
/workspace/.venv/bin/python -m patch_sr.verify --quick     # 仅单块 + 每用例头条（写入 results_quick/）
```

脚本不依赖当前工作目录；也可用脚本路径直接运行
`/workspace/.venv/bin/python /workspace/patch_sr/verify.py`。
在全新机器上重建环境：`bash /workspace/patch_sr/setup_env.sh`
（自动识别 aarch64/x86_64，从阿里云 PyTorch 轮子镜像安装 CPU 版 torch）。

产物在 `patch_sr/results/`：

| 文件 | 内容 |
| --- | --- |
| `report.md` | 人读报告：用例表、103 变体逐项误差、每端片块核对、分阶段诊断、不变性 |
| `report.json` | 全量结构化结果（含每变体完整指标、路由、到达顺序、逐片块检查） |
| `summary.csv` | 每变体一行的误差与判定 |
| `prediction_positions.csv` | 头条变体全部预测元素，按 `(case,n,c_out,y,x)` 原图输出坐标 |
| `input_gradient_positions.csv` | 头条变体全部输入梯度，按 `(case,n,c_in,y,x)` 原图输入坐标 |
| `kernel_gradient_positions.csv` | 头条变体全部核梯度，按 `(case,c_in,c_out,kH,kW)` |
| `artifacts/<case>__headline.pt` | 完整张量包：权威 `x0/w0/label/mask_full`、参考与分片的 pred/gx/gw |
| `verification_full.log`、`run_sh_full.log` | 两次复跑的原始日志 |
| `failures/` | 仅当某变体超差时自动生成的可复现偏差包（本轮为空） |

## 按原图位置核对

```sh
# 找最大误差位置与接缝统计
.venv/bin/python -m patch_sr.position_check worst \
  patch_sr/results/artifacts/case5_sparse_label_routing__headline.pt

# 任意原图输出坐标的预测对照（N,Cout,Y,X）
.venv/bin/python -m patch_sr.position_check pred \
  patch_sr/results/artifacts/case1_asym_sr__headline.pt --n 0 --c 0 --y 12 --x 20

# 任意原图输入坐标的本地梯度拼回对照（N,Cin,Y,X）
.venv/bin/python -m patch_sr.position_check gx \
  patch_sr/results/artifacts/case1_asym_sr__headline.pt --n 0 --c 0 --y 3 --x 4

# 共享核单个元素（Cin,Cout,kH,kW）
.venv/bin/python -m patch_sr.position_check gw \
  patch_sr/results/artifacts/case1_asym_sr__headline.pt --c0 0 --c1 0 --kH 1 --kW 2
```

CSV 可用任意表格工具逐行核对；`torch.load(..., weights_only=False)` 后
`dist_*` 是分片协议结果、`ref_*` 是独立整图参考。

## 偏差复现与分阶段诊断

若验证中出现超差，`verify` 会把该变体固化到
`results/failures/<case>__<variant>/`：`bundle.pt`（完整 float64 张量与实测对照）、
`config.json`、`measured.json`、`REPRODUCE.md`。接手者运行：

```sh
.venv/bin/python -m patch_sr.reproduce --bundle \
  patch_sr/results/failures/<case>__<variant>
# 或对任意头条 artifact：
.venv/bin/python -m patch_sr.reproduce --artifact \
  patch_sr/results/artifacts/case1_asym_sr__headline.pt
```

`reproduce` 会重跑**原变体 + 单块基线 + 同切法 sorted/连续布局探针**，
把实测写入 `recheck.json`，并自动判定偏差属于：

1. **单块时已经存在**（几何/语义对应或参考问题）；
2. **随分片出现**（同切法连续布局即超差：路由坐标、接缝落点、跨片累加、梯度回传）；
3. **随到达顺序或视图布局变化**（单块与同切法连续均对齐，仅乱序/非连续视图超差）；
4. **预测已对齐，仅损失或梯度出错**（全局 K 缩放、掩码展开、反向切片、核梯度求和）；
5. 本次未复现（顺序相关浮点抖动）。

故障保存与四类诊断分支已在 `/tmp` 演练脚本中验证通过（未污染交付目录）。

## 算法与协议

### 1. PyTorch 语义的几何模型

固定 `groups=1, bias=None, dilation=1, output_padding=0`，尺寸遵循

```
H_out = (H_in-1)*sh - 2*ph + kH ;  W_out = (W_in-1)*sw - 2*pw + kW
```

转置卷积等价于“原始散射画布 + 四周裁剪”：先以 `padding=0` 做转置散射，
原始画布尺寸 `R_H=(H_in-1)*sh+kH`，输入行 `i` 的抽头 `kh` 落在原始行
`r=i*sh+kh`，最终输出行 `o=r-ph`。`semantics_check` 对全部用例验证了
该裁剪模型与 `F.conv_transpose2d(..., padding=p)` 在 float64 下**逐位相等**，
并复核了 1×1 输入、3×3 核、s=p=1 只取中心抽头的手算用例（值为核中心 5）。

### 2. 两套独立网格与路由

* 输入分区在输入网格 `H_in×W_in` 上按行/列切点切成互不重叠的片块，每片有
  全局原点 `(iy0,ix0)`；输出分区在输出网格 `H_out×W_out` 上**独立**切分。
* 对每个输入片块 `i`，端内用自己的片块调用
  `F.conv_transpose2d(x_i, w, stride=s, padding=0)` 得到片块局部原始画布 `z_i`
  （尺寸 `R_hi×R_wi`）。其局部原始行 `q` 与全局输出行的关系为
  `o = iy0*sh + q - ph`。
* `geometry.build_routes` 枚举每个非空 `(输入片块, 输出片块)` 路由，记录
  `z_i` 上的原始切片 `raw_*` 与输出片块内的落点 `dst_*`（同形、边界断言）。
  多条路由的 `dst` 区域允许重叠——接缝像素正是这样被多个输入片块的部分贡献
  累加而成（报告第 4 节给出每个输出片块的路由数与 `覆盖≥2 输入片块` 的
  接缝单元数，最大覆盖到 4）。

### 3. 前向（各端用手上片块）

* `InputEnd` 只持有自己的 `x_i`；`OutputEnd` 只持有自己的预测累加器与
  可选标注/掩码。原始输入与标注从不进入消息。
* 输入端计算 `z_i` 后，把每条路由的切片 `.detach()` 打包成 `ForwardMessage`
  经 `Bus` 投递；`Bus` 支持 `sorted / reverse / 固定种子 shuffle` 三种到达顺序，
  顺序完整记录在结果与报告中。
* 输出端按路由把部分贡献 `+=` 到自己的完整预测片块；因此无标注片块同样得到
  完整预测，接缝像素包含全部相关输入片块。

### 4. 全局 MSE 与反向梯度

* 每个输出端在自己的完整预测片块上计算
  `SSE_t = Σ (P-Y)^2·M` 与标注标量数 `K_t`（无标注片块为 0；掩码按元素）。
  协调端求和得到全批 `MSE = ΣSSE_t / K`，`K=全批已标注标量元素数`
  （通道维计入；CSV/JSON 同时记录 K）。
* 输出端计算 `gP_t = 2(P-Y)·M / K`，沿同一条路由把目标区域梯度切片作为
  `GradientMessage` 发回输入端。
* 输入端把各梯度切片拼到自己的原始画布梯度 `gZ_i`（同一 `z_i` 的不同路由
  切片互不重叠），再调用 `torch.autograd.grad(z_i, (x_i, w), grad_outputs=gZ_i)`
  得到：
  - `gX_i`：该片块的本地输入梯度，验证器按全局原点写回整图位置
    `[iy0:iy0+h, ix0:ix0+w]`，即“按原图位置交回各输入端的本地梯度”；
  - `gW_i`：该端对共享核的梯度贡献；协调端按输入端 id 求和得到
    `gW = Σ_i gW_i`，即共享卷积核梯度。
* 参考路径 `reference.full_image_reference` 直接在完整 `x0/w0` 上调用
  带给定 padding 的 `F.conv_transpose2d` 并一次 `autograd.grad`，与分片路径
  代码完全独立；两者使用同一组固定种子数据与同一 MSE 约定。

### 5. 用例矩阵（固定种子、可复跑）

| 用例 | 几何 (k / s / p) | N, Cin→Cout | 输入×输出 | 默认切法(入/出) | 标注覆盖 |
| --- | --- | --- | --- | --- | --- |
| case1_asym_sr | 3×5 / 2×3 / 1×2 | 2, 3→3 | 7×9 → 13×25 | 2×2 / 2×3 | 1 个无标注片、2 个掩码片 |
| case2_heavy_overlap | 5×4 / 1×2 / 2×1 | 2, 2→4 | 5×6 → 5×12 | 2×2 / 2×3 | 1 无标注、1 掩码 |
| case3_batch_wider | 4×2 / 2×2 / 1×1 | 4, 4→6 | 10×12 → 20×22 | 3×2 / 3×3 | 1 无标注、1 掩码 |
| case4_stride_gaps | 2×3 / 3×2 / 1×2（步长大于核，原始散射有空洞） | 3, 2→3 | 4×5 → 9×7 | 2×2 / 2×2 | 1 无标注、1 掩码 |
| case5_sparse_label_routing | 同 case1 | 2, 3→3 | 7×9 → 13×25 | 2×2 / 2×2 | **仅 1 个输出片块有标注** |

每个用例运行 1 个单块基线 + 每个切法方案（默认 + 2 组额外切法，case5 为 1 组）
× 7 个变体：sorted 连续、shuffle（用例种子）连续、reverse、shuffle+防护列
非连续输入视图、shuffle+NHWC permute 视图、sorted+核防护偏移非连续视图、
shuffle+双视图（头条）。合计 103 变体。

`case5` 的实测路由证据：仅标注输出 tile1（原图 `[0,6)×[12,25)`，K=468）时，
恰好只有右侧列带的两个输入端 tile1 `(0,4)` 与 tile3 `(3,4)` 收到非零本地梯度
（范数 0.160 / 0.0357），左侧列带两端梯度严格为 0；四个无标注/未标注输出
片块的预测范数均在 11~15 且与参考对齐——直接证明“其他输出片块上的标注仍可能
影响任一输入端持有的梯度”，以及无标注片块预测完整。

### 6. 视图布局不变性

布局构造器（`cases.build_input_patches/build_kernel`）产出逻辑值相同但内存
步长不同的张量：防护行列缓冲上的切片（沿 H/W 均非连续）、NHWC 物理存储再
permute 回 NCHW 的视图、核在 `(Cin,Cout,kH+2,kW+4)` 缓冲中的偏移视图、
核按 `(kH,kW,Cin,Cout)` 存储再 permute 的视图。引擎不假设连续性，直接把
这些视图交给 PyTorch 算子与 autograd；全部布局变体与参考的误差仍在 1e-15~1e-16。

## 代码职责

```
patch_sr/
├── geometry.py        # ConvGeom/Partition/Tile/Route、尺寸公式、路由枚举、接缝统计
├── engine.py          # InputEnd/OutputEnd/Bus/DistributedPatchTrainer、结果拼装
├── reference.py       # 独立双精度整图 F.conv_transpose2d + MSE + autograd 参考
├── metrics.py         # 逐元素 OR 门限与误差报告
├── cases.py           # 5 个固定种子用例、切法方案、布局构造器、变体矩阵
├── verify.py          # 矩阵执行、report.json/md、summary.csv、逐坐标 CSV、失败包
├── reproduce.py       # 复跑 bundle/artifact + 单块/同切法探针 + 阶段诊断
├── position_check.py  # 按原图坐标查询 pred/gx/gw 与 worst
├── semantics_check.py # 手算用例 + 尺寸公式 + 原始画布裁剪逐位核对
├── setup_env.sh       # 重建 .venv 并安装 CPU torch（aarch64/x86_64）
└── requirements.txt
../run_patch_sr_verify.sh   # 仓库根的一键入口（语义自检 + 全量验证）
```

## 范围说明

这是一个**传输无关的协议参考实现**：工作端、消息与总线在单进程内显式建模，
但每个端只访问自己的片块/标注，跨端消息只含中间部分张量与梯度切片，
到达顺序可复现地扰动。把 `Bus.deliver` 替换为 RPC/进程队列（消息体就是这里的
张量切片与路由坐标）即可映射到真实分布式部署，数学与路由无需改动。
所有数值路径均为 float64；判定使用任务指定的逐元素 OR 门限
（`abs ≤ 1e-8` 或 `abs/|ref| ≤ 1e-6`），报告同时给出 `torch.allclose`
组合门限结果与最坏坐标。
