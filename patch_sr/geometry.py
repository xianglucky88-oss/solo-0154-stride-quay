"""分片转置卷积训练的坐标几何与路由。

语义基准是 PyTorch 公开的二维单组转置卷积
(``torch.nn.functional.conv_transpose2d`` / ``nn.ConvTranspose2d``)，
本任务固定 ``groups=1, bias=None, dilation=1, output_padding=0``。

尺寸公式::

    H_out = (H_in - 1) * sh - 2 * ph + kH
    W_out = (W_in - 1) * sw - 2 * pw + kW

一个等价且便于分片的解释是“原始散射画布 + 四周裁剪”：

* 先在步长网格上做零填充的转置散射，原始画布尺寸为
  ``R_H = (H_in - 1) * sh + kH``；
* 输入行 ``i`` 的卷积核抽头 ``kh`` 落在原始行 ``r = i*sh + kh``；
* 最终输出行 ``o = r - ph``，即把原始画布裁掉四周 ``p`` 行/列。

输入片块在**输入网格**上按全局原点切分；输出片块在**输出网格**上独立切分。
本模块只负责把“某个输入片块的原始画布切片”映射到“某个输出片块的目标区域”，
不涉及任何张量运算或通信。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

Pair = Tuple[int, int]


@dataclass(frozen=True)
class ConvGeom:
    """转置卷积的全部几何参数（dilation/output_padding 保留字段以便核对）。"""

    kH: int
    kW: int
    sh: int
    sw: int
    ph: int
    pw: int
    dH: int = 1
    dW: int = 1
    opH: int = 0
    opW: int = 0

    def __post_init__(self) -> None:
        for name in ("kH", "kW", "sh", "sw"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数，得到 {getattr(self, name)}")
        for name in ("ph", "pw", "dH", "dW", "opH", "opW"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负，得到 {getattr(self, name)}")
        if self.dH != 1 or self.dW != 1 or self.opH != 0 or self.opW != 0:
            raise ValueError("本验证任务固定 dilation=1 且 output_padding=0")

    # -- PyTorch 公开公式 -------------------------------------------------
    def out_size(self, h_in: int, w_in: int) -> Pair:
        h_out = (h_in - 1) * self.sh - 2 * self.ph + self.dH * (self.kH - 1) + self.opH + 1
        w_out = (w_in - 1) * self.sw - 2 * self.pw + self.dW * (self.kW - 1) + self.opW + 1
        return int(h_out), int(w_out)

    def raw_size(self, h_in: int, w_in: int) -> Pair:
        """``padding=0`` 的 conv_transpose2d 输出，即未裁剪的散射画布。"""
        r_h = (h_in - 1) * self.sh + self.dH * (self.kH - 1) + 1
        r_w = (w_in - 1) * self.sw + self.dW * (self.kW - 1) + 1
        return int(r_h), int(r_w)

    def as_dict(self) -> dict:
        return {
            "kH": self.kH, "kW": self.kW,
            "sh": self.sh, "sw": self.sw,
            "ph": self.ph, "pw": self.pw,
            "dH": self.dH, "dW": self.dW,
            "opH": self.opH, "opW": self.opW,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConvGeom":
        return cls(
            kH=int(d["kH"]), kW=int(d["kW"]),
            sh=int(d["sh"]), sw=int(d["sw"]),
            ph=int(d["ph"]), pw=int(d["pw"]),
            dH=int(d.get("dH", 1)), dW=int(d.get("dW", 1)),
            opH=int(d.get("opH", 0)), opW=int(d.get("opW", 0)),
        )


@dataclass(frozen=True)
class Tile:
    """一个网格上的矩形片块，坐标均为所属整图的全局半开区间。"""

    tid: int
    r0: int
    r1: int
    c0: int
    c1: int

    @property
    def h(self) -> int:
        return self.r1 - self.r0

    @property
    def w(self) -> int:
        return self.c1 - self.c0

    @property
    def origin(self) -> Pair:
        return (self.r0, self.c0)

    def as_dict(self) -> dict:
        return {"tid": self.tid, "r0": self.r0, "r1": self.r1,
                "c0": self.c0, "c1": self.c1}


@dataclass(frozen=True)
class Partition:
    """把一个 ``H x W`` 网格按行/列边界切成的片块集合（互不重叠、覆盖全网格）。"""

    grid_h: int
    grid_w: int
    row_bounds: Tuple[int, ...]
    col_bounds: Tuple[int, ...]
    tiles: Tuple[Tile, ...]

    def tile_by_id(self, tid: int) -> Tile:
        return self.tiles[tid]

    def as_dict(self) -> dict:
        return {
            "grid_h": self.grid_h, "grid_w": self.grid_w,
            "row_bounds": list(self.row_bounds),
            "col_bounds": list(self.col_bounds),
            "tiles": [t.as_dict() for t in self.tiles],
        }


def make_partition(grid_h: int, grid_w: int,
                   row_cuts: Sequence[int] = (),
                   col_cuts: Sequence[int] = ()) -> Partition:
    """按内部切分点构造分区。

    ``row_cuts``/``col_cuts`` 是严格递增的内部边界坐标（不含 0 和网格尺寸）。
    传空序列表示该方向只有一整块。
    """
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("网格尺寸必须为正")
    rb = [0] + [int(x) for x in row_cuts] + [int(grid_h)]
    cb = [0] + [int(x) for x in col_cuts] + [int(grid_w)]
    if any(b <= a for a, b in zip(rb, rb[1:])):
        raise ValueError(f"行边界必须严格递增且落在 (0,{grid_h}) 内: {rb}")
    if any(b <= a for a, b in zip(cb, cb[1:])):
        raise ValueError(f"列边界必须严格递增且落在 (0,{grid_w}) 内: {cb}")
    if rb[-1] != grid_h or cb[-1] != grid_w:
        raise ValueError("边界未覆盖整个网格")
    tiles: List[Tile] = []
    tid = 0
    for ri in range(len(rb) - 1):
        for ci in range(len(cb) - 1):
            tiles.append(Tile(tid, rb[ri], rb[ri + 1], cb[ci], cb[ci + 1]))
            tid += 1
    return Partition(grid_h, grid_w, tuple(rb), tuple(cb), tuple(tiles))


@dataclass(frozen=True)
class Route:
    """一条“输入片块原始画布切片 -> 输出片块目标区域”的路由。

    * ``raw_*``：在输入片块自身的 ``padding=0`` 转置结果 ``z_i`` 上的切片；
    * ``dst_*``：在输出片块预测张量上的落点（片块局部坐标）。

    两者空间尺寸必然相等。多个 Route 的 ``dst`` 区域可以重叠——这正是接缝
    像素同时接收多个输入片块贡献的情形。
    """

    input_id: int
    output_id: int
    ra0: int
    ra1: int
    ca0: int
    ca1: int
    dr0: int
    dr1: int
    dc0: int
    dc1: int

    @property
    def raw_h(self) -> int:
        return self.ra1 - self.ra0

    @property
    def raw_w(self) -> int:
        return self.ca1 - self.ca0

    @property
    def dst_h(self) -> int:
        return self.dr1 - self.dr0

    @property
    def dst_w(self) -> int:
        return self.dc1 - self.dc0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def build_routes(in_part: Partition, out_part: Partition, geom: ConvGeom) -> List[Route]:
    """枚举所有非空的 (输入片块, 输出片块) 几何路由。"""
    routes: List[Route] = []
    for it in in_part.tiles:
        raw_h, raw_w = geom.raw_size(it.h, it.w)
        for ot in out_part.tiles:
            # 输出行区间 [ot.r0, ot.r1) 对应的片块局部原始行 q：
            #   o = it.r0*sh + q - ph  =>  q = o - it.r0*sh + ph
            qr_lo = ot.r0 - it.r0 * geom.sh + geom.ph
            qr_hi = ot.r1 - it.r0 * geom.sh + geom.ph
            ra0 = max(0, qr_lo)
            ra1 = min(raw_h, qr_hi)
            if ra1 <= ra0:
                continue
            dr0 = ra0 - qr_lo
            dr1 = dr0 + (ra1 - ra0)

            qc_lo = ot.c0 - it.c0 * geom.sw + geom.pw
            qc_hi = ot.c1 - it.c0 * geom.sw + geom.pw
            ca0 = max(0, qc_lo)
            ca1 = min(raw_w, qc_hi)
            if ca1 <= ca0:
                continue
            dc0 = ca0 - qc_lo
            dc1 = dc0 + (ca1 - ca0)

            # 不变量：切片与落点同形，落点在输出片块内部。
            assert ra1 - ra0 == dr1 - dr0
            assert ca1 - ca0 == dc1 - dc0
            assert 0 <= dr0 < dr1 <= ot.h
            assert 0 <= dc0 < dc1 <= ot.w
            routes.append(Route(
                input_id=it.tid, output_id=ot.tid,
                ra0=ra0, ra1=ra1, ca0=ca0, ca1=ca1,
                dr0=dr0, dr1=dr1, dc0=dc0, dc1=dc1,
            ))
    return routes


def seam_audit(routes: Sequence[Route], out_part: Partition) -> dict:
    """统计每个输出片块上被 >=2 条路由覆盖的接缝像素数（按路由覆盖次数）。

    只做几何统计，供报告证明接缝多片块影响被完整累加。
    """
    cover = {ot.tid: [[0] * ot.w for _ in range(ot.h)] for ot in out_part.tiles}
    seam_pixels = {}
    total_cells = 0
    multi_cells = 0
    max_cover = 0
    for ot in out_part.tiles:
        counts = cover[ot.tid]
        for r in routes:
            if r.output_id != ot.tid:
                continue
            for i in range(r.dr0, r.dr1):
                row = counts[i]
                for j in range(r.dc0, r.dc1):
                    row[j] += 1
        multi = sum(1 for row in counts for v in row if v >= 2)
        tile_max = max((v for row in counts for v in row), default=0)
        seam_pixels[ot.tid] = {
            "tile": ot.as_dict(),
            "pixels_covered_by_ge2_input_patches": multi,
            "max_route_cover": tile_max,
        }
        total_cells += ot.h * ot.w
        multi_cells += multi
        max_cover = max(max_cover, tile_max)
    return {
        "output_tiles": seam_pixels,
        "total_output_cells": total_cells,
        "seam_cells_ge2": multi_cells,
        "max_route_cover": max_cover,
    }
