"""验证用例库：固定种子的双精度整图数据、切分方案与张量视图布局。

所有用例都刻意包含：
* 非对称卷积核（kH != kW 或抽头形状非方形）；
* 非单位步长（sh != 1 或 sw != 1）；
* 非零填充（ph>0 且/或 pw>0）；
* 与输入网格独立的输出网格切法；
* 完全无标注的输出片块、带随机掩码的片块，以及仅标注单个片块的
  跨端梯度路由用例。

布局构造器产出的逻辑数值与连续整图切片完全相同，但内存步长/视图不同，
用于验证引擎不依赖连续布局。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .geometry import ConvGeom, Partition, make_partition

# 布局标识
LAYOUT_CONTIG = "contiguous"          # 工人自持的连续片块副本
LAYOUT_GUARD = "guard_view"           # 带防护行列的自有缓冲上的非连续切片
LAYOUT_NHWC = "nhwc_view"             # 以 NHWC 物理布局存储、再 permute 回 NCHW 逻辑
KERNEL_CONTIG = "kernel_contiguous"
KERNEL_TAPGUARD = "kernel_tap_guard"  # 核在更大的自有缓冲中带防护偏移的非连续视图
KERNEL_PERMUTED = "kernel_permuted"   # 核按 (kH,kW,Cin,Cout) 存储后 permute 回逻辑形状


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    title: str
    n_batch: int
    c_in: int
    c_out: int
    geom: ConvGeom
    h_in: int
    w_in: int
    in_cuts: Tuple[int, ...]                 # 默认输入分区内部切点
    out_cuts: Tuple[int, ...]                # 默认输出分区内部切点
    seed: int
    unlabeled_tiles: Tuple[int, ...]
    masked_tiles: Dict[int, Tuple[int, float]]  # output tile id -> (mask seed, keep prob)
    extra_partitions: Tuple[Tuple[str, Tuple[int, ...], Tuple[int, ...],
                                      Tuple[int, ...], Tuple[int, ...]], ...]
    sparse_only_tile: Optional[int] = None   # 若设置，仅该默认输出片块有标注

    @property
    def h_out(self) -> int:
        return self.geom.out_size(self.h_in, self.w_in)[0]

    @property
    def w_out(self) -> int:
        return self.geom.out_size(self.h_in, self.w_in)[1]

    def to_config_dict(self) -> dict:
        d = dict(self.__dict__)
        d["geom"] = self.geom.as_dict()
        d["in_cuts"] = list(self.in_cuts)
        d["out_cuts"] = list(self.out_cuts)
        d["unlabeled_tiles"] = list(self.unlabeled_tiles)
        d["masked_tiles"] = {str(k): list(v) for k, v in self.masked_tiles.items()}
        d["extra_partitions"] = [
            {"name": n, "in_rows": list(ir), "in_cols": list(ic),
             "out_rows": list(or_), "out_cols": list(oc)}
            for (n, ir, ic, or_, oc) in self.extra_partitions
        ]
        return d


@dataclass
class Case:
    spec: CaseSpec
    in_part: Partition
    out_part: Partition
    x0: torch.Tensor                 # (N, Cin, Hin, Win) float64 权威原始输入
    w0: torch.Tensor                 # (Cin, Cout, kH, kW) float64 权威共享核
    label: torch.Tensor              # (N, Cout, Hout, Wout) float64 权威标注图
    mask_full: torch.Tensor          # (N, Cout, Hout, Wout) bool 全批标注掩码


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

def _build_specs() -> List[CaseSpec]:
    g_main = ConvGeom(kH=3, kW=5, sh=2, sw=3, ph=1, pw=2)
    g_heavy = ConvGeom(kH=5, kW=4, sh=1, sw=2, ph=2, pw=1)
    g_wide = ConvGeom(kH=4, kW=2, sh=2, sw=2, ph=1, pw=1)
    g_gap = ConvGeom(kH=2, kW=3, sh=3, sw=2, ph=1, pw=2)

    return [
        CaseSpec(
            case_id="case1_asym_sr",
            title="非对称 3x5 核 / 步长 2x3 / 填充 1x2，RGB 超分主用例",
            n_batch=2, c_in=3, c_out=3, geom=g_main, h_in=7, w_in=9,
            in_cuts=(3,), out_cuts=(5,), seed=101,
            unlabeled_tiles=(5,),
            masked_tiles={1: (1101, 0.75), 3: (1103, 0.5)},
            extra_partitions=(
                ("fine_3x3_in_3x4_out", (2, 5), (2, 6), (4, 9), (6, 13, 20)),
                ("coarse_2x2_in_2x3_out", (4,), (5,), (6,), (8, 17)),
            ),
        ),
        CaseSpec(
            case_id="case2_heavy_overlap",
            title="高重叠 5x4 核 / 步长 1x2 / 填充 2x1，接缝多片块影响",
            n_batch=2, c_in=2, c_out=4, geom=g_heavy, h_in=5, w_in=6,
            in_cuts=(2,), out_cuts=(2,), seed=202,
            unlabeled_tiles=(2,),
            masked_tiles={3: (2203, 0.6)},
            extra_partitions=(
                ("irreg_3x2_in_1x4_out", (1, 3), (2, 4), (), (3, 6, 9)),
                ("fine_2x3_in_3x2_out", (1, 4), (2, 5), (1, 3), (5,)),
            ),
        ),
        CaseSpec(
            case_id="case3_batch_wider",
            title="批 4 / 通道 4->6，4x2 非对称核 / 步长 2 / 填充 1",
            n_batch=4, c_in=4, c_out=6, geom=g_wide, h_in=10, w_in=12,
            in_cuts=(3, 7), out_cuts=(6, 14), seed=303,
            unlabeled_tiles=(8,),
            masked_tiles={4: (3304, 0.7)},
            extra_partitions=(
                ("3x2_in_4x2_out", (5,), (3, 8), (5, 10, 15), (11,)),
                ("fine_4x3_in_2x3_out", (2, 5, 8), (3, 7, 10), (7,), (5, 12, 17)),
            ),
        ),
        CaseSpec(
            case_id="case4_stride_gaps",
            title="步长大于核导致原始散射有空洞：3x2 步长 / 2x3 核 / 填充 1x2",
            n_batch=3, c_in=2, c_out=3, geom=g_gap, h_in=4, w_in=5,
            in_cuts=(2,), out_cuts=(4,), seed=404,
            unlabeled_tiles=(3,),
            masked_tiles={0: (4400, 0.8)},
            extra_partitions=(
                ("single_in_2x2_out", (), (), (), (3,)),
                ("2x3_in_3x2_out", (1, 3), (2, 4), (2, 6), (3,)),
            ),
        ),
        CaseSpec(
            case_id="case5_sparse_label_routing",
            title="仅标注一个输出片块：验证跨端梯度路由与接缝多输入端贡献",
            n_batch=2, c_in=3, c_out=3, geom=g_main, h_in=7, w_in=9,
            in_cuts=(3,), out_cuts=(6,), seed=505,
            unlabeled_tiles=(0, 2, 3),
            masked_tiles={},
            extra_partitions=(
                ("fine_3x3_in_2x3_out", (2, 5), (2, 6), (4, 9), (8, 16)),
            ),
            sparse_only_tile=1,
        ),
    ]


def all_specs() -> List[CaseSpec]:
    return _build_specs()


def spec_by_id(case_id: str) -> CaseSpec:
    for s in _build_specs():
        if s.case_id == case_id:
            return s
    raise KeyError(case_id)


# ---------------------------------------------------------------------------
# 权威数据生成
# ---------------------------------------------------------------------------

def default_partitions(spec: CaseSpec) -> Tuple[Partition, Partition]:
    in_part = make_partition(spec.h_in, spec.w_in, spec.in_cuts, _in_col_cuts_for(spec))
    out_part = make_partition(spec.h_out, spec.w_out, spec.out_cuts, _col_cuts_for(spec))
    return in_part, out_part


def build_case(spec: CaseSpec) -> Case:
    g = torch.Generator(device="cpu").manual_seed(spec.seed)
    x0 = torch.randn(spec.n_batch, spec.c_in, spec.h_in, spec.w_in,
                      generator=g, dtype=torch.float64) * 0.6
    w0 = torch.randn(spec.c_in, spec.c_out, spec.geom.kH, spec.geom.kW,
                      generator=g, dtype=torch.float64) * 0.35
    h_out, w_out = spec.h_out, spec.w_out
    label = torch.randn(spec.n_batch, spec.c_out, h_out, w_out,
                        generator=g, dtype=torch.float64) * 1.0

    in_part, out_part = default_partitions(spec)

    mask_full = torch.zeros(spec.n_batch, spec.c_out, h_out, w_out, dtype=torch.bool)
    n_tiles = len(out_part.tiles)
    for t in out_part.tiles:
        tid = t.tid
        if spec.sparse_only_tile is not None:
            if tid != spec.sparse_only_tile:
                continue  # 该片完全无标注
            mask_full[:, :, t.r0:t.r1, t.c0:t.c1] = True
            continue
        if tid in spec.unlabeled_tiles:
            continue
        if tid in spec.masked_tiles:
            mseed, keep = spec.masked_tiles[tid]
            mg = torch.Generator(device="cpu").manual_seed(mseed)
            m = torch.rand(spec.n_batch, spec.c_out, t.h, t.w, generator=mg) < keep
            mask_full[:, :, t.r0:t.r1, t.c0:t.c1] = m
        else:
            mask_full[:, :, t.r0:t.r1, t.c0:t.c1] = True

    return Case(spec=spec, in_part=in_part, out_part=out_part,
                x0=x0, w0=w0, label=label, mask_full=mask_full)


def _in_col_cuts_for(spec: CaseSpec) -> Tuple[int, ...]:
    # 与行切点不同的一组默认列切点，保证“各自的网格”独立。
    table = {
        "case1_asym_sr": (4,),
        "case2_heavy_overlap": (3,),
        "case3_batch_wider": (5,),
        "case4_stride_gaps": (2,),
        "case5_sparse_label_routing": (4,),
    }
    return table[spec.case_id]


def _col_cuts_for(spec: CaseSpec) -> Tuple[int, ...]:
    table = {
        "case1_asym_sr": (7, 16),
        "case2_heavy_overlap": (4, 8),
        "case3_batch_wider": (7, 15),
        "case4_stride_gaps": (3,),
        "case5_sparse_label_routing": (12,),
    }
    return table[spec.case_id]


def partition_for(spec: CaseSpec,
                  part_name: str) -> Tuple[Partition, Partition]:
    """按变体名返回 (输入分区, 输出分区)；``default`` 为用例默认切法，
    ``single`` 为单块基线，其余来自 extra_partitions。"""
    if part_name == "default":
        return default_partitions(spec)
    if part_name == "single":
        return (make_partition(spec.h_in, spec.w_in),
                make_partition(spec.h_out, spec.w_out))
    for (name, ir, ic, or_, oc) in spec.extra_partitions:
        if name == part_name:
            return (make_partition(spec.h_in, spec.w_in, ir, ic),
                    make_partition(spec.h_out, spec.w_out, or_, oc))
    raise KeyError(part_name)


# ---------------------------------------------------------------------------
# 按分区与布局构造各端持有的片块 / 标注包
# ---------------------------------------------------------------------------

def build_input_patches(x0: torch.Tensor, in_part: Partition, layout: str
                         ) -> Dict[int, torch.Tensor]:
    """每个输入端得到自己的片块张量（逻辑值 = x0 对应坐标切片）。

    返回的每个张量都已 ``requires_grad_(True)``，且其存储归该端所有
    （连续副本或自有缓冲上的视图）。
    """
    patches: Dict[int, torch.Tensor] = {}
    n, ci = x0.shape[0], x0.shape[1]
    for t in in_part.tiles:
        base = x0[:, :, t.r0:t.r1, t.c0:t.c1]
        if layout == LAYOUT_CONTIG:
            p = base.detach().contiguous().clone()
        elif layout == LAYOUT_GUARD:
            gh, gw = 2, 3
            buf = torch.zeros((n, ci, t.h + 2 * gh, t.w + 2 * gw),
                              dtype=x0.dtype)
            buf[:, :, gh:gh + t.h, gw:gw + t.w] = base.detach()
            p = buf[:, :, gh:gh + t.h, gw:gw + t.w]
        elif layout == LAYOUT_NHWC:
            buf = base.detach().permute(0, 2, 3, 1).contiguous()  # (N,H,W,C)
            p = buf.permute(0, 3, 1, 2)                           # 逻辑 NCHW 视图
        else:
            raise ValueError(f"未知输入布局 {layout!r}")
        p.requires_grad_(True)
        patches[t.tid] = p
    return patches


def build_kernel(w0: torch.Tensor, layout: str) -> torch.Tensor:
    """构造所有输入端共享的核张量（同一对象传入各端）。"""
    ci, co, kH, kW = w0.shape
    if layout == KERNEL_CONTIG:
        w = w0.detach().contiguous().clone()
    elif layout == KERNEL_TAPGUARD:
        buf = torch.zeros((ci, co, kH + 2, kW + 4), dtype=w0.dtype)
        buf[:, :, 1:1 + kH, 2:2 + kW] = w0.detach()
        w = buf[:, :, 1:1 + kH, 2:2 + kW]
    elif layout == KERNEL_PERMUTED:
        buf = w0.detach().permute(2, 3, 0, 1).contiguous()  # (kH,kW,Cin,Cout)
        w = buf.permute(2, 3, 0, 1)                          # 逻辑 (Cin,Cout,kH,kW)
    else:
        raise ValueError(f"未知核布局 {layout!r}")
    w.requires_grad_(True)
    return w


def build_output_bundle(out_part: Partition, label_full: torch.Tensor,
                        mask_full: torch.Tensor
                        ) -> Tuple[Dict[int, Optional[torch.Tensor]],
                                   Dict[int, Optional[torch.Tensor]]]:
    """把全局标注图/掩码按输出分区切给各输出端。

    掩码全 False 的片块视为“无标注片块”（label=None）；掩码全覆盖则
    mask=None（端内按全标注处理）；否则携带局部 bool 掩码。
    """
    labels: Dict[int, Optional[torch.Tensor]] = {}
    masks: Dict[int, Optional[torch.Tensor]] = {}
    for t in out_part.tiles:
        m_tile = mask_full[:, :, t.r0:t.r1, t.c0:t.c1]
        if not bool(m_tile.any()):
            labels[t.tid] = None
            masks[t.tid] = None
        else:
            labels[t.tid] = label_full[:, :, t.r0:t.r1, t.c0:t.c1].detach().clone()
            if bool(m_tile.all()):
                masks[t.tid] = None
            else:
                masks[t.tid] = m_tile.detach().clone()
    return labels, masks


# ---------------------------------------------------------------------------
# 变体矩阵定义
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    part_name: str
    order_mode: str
    order_seed: int
    input_layout: str
    kernel_layout: str
    is_single_baseline: bool = False
    is_headline: bool = False


def variant_matrix(spec: CaseSpec) -> List[VariantSpec]:
    """每个用例要跑的全部变体：单块基线 + 切法 × 顺序 × 视图布局轴。"""
    vs: List[VariantSpec] = [
        VariantSpec("single_block", "single", "sorted", 0,
                    LAYOUT_CONTIG, KERNEL_CONTIG, is_single_baseline=True),
    ]
    part_names = ["default"] + [p[0] for p in spec.extra_partitions]
    for pname in part_names:
        tag = pname.replace("-", "_")
        vs.append(VariantSpec(f"{tag}__sorted_contig", pname, "sorted", 0,
                              LAYOUT_CONTIG, KERNEL_CONTIG))
        vs.append(VariantSpec(f"{tag}__shuffle_s{spec.seed}_contig", pname,
                              "shuffle", spec.seed, LAYOUT_CONTIG, KERNEL_CONTIG))
        vs.append(VariantSpec(f"{tag}__reverse_contig", pname, "reverse", 0,
                              LAYOUT_CONTIG, KERNEL_CONTIG))
        vs.append(VariantSpec(f"{tag}__shuffle_guard_view", pname,
                              "shuffle", spec.seed + 7, LAYOUT_GUARD, KERNEL_CONTIG))
        vs.append(VariantSpec(f"{tag}__shuffle_nhwc_view", pname,
                              "shuffle", spec.seed + 13, LAYOUT_NHWC, KERNEL_CONTIG))
        vs.append(VariantSpec(f"{tag}__sorted_kernel_tapguard", pname,
                              "sorted", 0, LAYOUT_CONTIG, KERNEL_TAPGUARD))
        vs.append(VariantSpec(f"{tag}__shuffle_both_views", pname,
                              "shuffle", spec.seed + 21, LAYOUT_NHWC, KERNEL_PERMUTED,
                              is_headline=(pname == "default")))
    return vs


def headline_variant(spec: CaseSpec) -> VariantSpec:
    for v in variant_matrix(spec):
        if v.is_headline:
            return v
    raise RuntimeError("缺少 headline 变体")
