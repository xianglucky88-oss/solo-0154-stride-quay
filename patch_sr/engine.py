"""按片块路由的转置卷积训练引擎（单进程模拟多工作端协议）。

设计要点
--------
* ``InputEnd`` 只持有自己的输入片块 ``x_i``（含其原图全局原点），
  ``OutputEnd`` 只持有自己负责的输出片块预测、可选标注与掩码；
  原始输入与标注从不离开所属端。
* 前向：每个输入端用**自己手上的片块**调用 PyTorch 的
  ``conv_transpose2d(..., padding=0)`` 得到片块局部“原始散射画布”，
  再按 :class:`patch_sr.geometry.Route` 切出与各输出端相关的切片，
  以消息形式投递给对应输出端；输出端把所有到达的部分贡献累加到
  自己的完整预测片块上（接缝像素因此天然包含多个输入片块的贡献）。
* 反向：输出端按全批标注数 K 计算本地 ``dL/dP``，沿同一条路由把梯度
  切片发回输入端；输入端拼出自己原始画布上的上游梯度 ``gZ_i``，
  再用 PyTorch 自己的转置卷积反向（``torch.autograd.grad``）得到
  按原图位置对齐的本地输入梯度 ``gX_i`` 与该端对共享核的梯度贡献
  ``gW_i``；协调端求和得到共享卷积核梯度。
* 消息总线的投递顺序可配置（sorted / reverse / 固定种子 shuffle），
  用于验证“片块到达顺序”不变性。所有跨端消息只含中间部分张量，
  不含原始片块或标注。

该实现是传输无关的协议参考实现：把 :meth:`Bus.deliver` 换成 RPC/进程队列
即可分布式部署，数学与路由完全不变。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .geometry import ConvGeom, Partition, Route, build_routes, seam_audit


# ---------------------------------------------------------------------------
# 消息
# ---------------------------------------------------------------------------

@dataclass
class ForwardMessage:
    route: Route
    tensor: torch.Tensor  # z_i 的路由切片（已 detach 的部分贡献）


@dataclass
class GradientMessage:
    route: Route
    tensor: torch.Tensor  # 输出预测梯度在目标区域上的切片


# ---------------------------------------------------------------------------
# 工作端
# ---------------------------------------------------------------------------

class InputEnd:
    """一个输入端：只拥有一个输入网格片块。"""

    def __init__(self, wid: int, tile, x: torch.Tensor):
        self.wid = wid
        self.tile = tile
        self.x = x  # 形状 (N, Cin, tile.h, tile.w)，可为非连续视图
        self.z: Optional[torch.Tensor] = None       # 片块原始散射画布（带 autograd 图）
        self.g_raw: Optional[torch.Tensor] = None   # 拼回的上游梯度
        self.local_grad: Optional[torch.Tensor] = None
        self.kernel_grad_part: Optional[torch.Tensor] = None

    def forward_raw(self, w: torch.Tensor, geom: ConvGeom) -> torch.Tensor:
        self.z = F.conv_transpose2d(
            self.x, w,
            stride=(geom.sh, geom.sw),
            padding=(0, 0),
            dilation=(geom.dH, geom.dW),
            output_padding=(geom.opH, geom.opW),
            groups=1,
            bias=None,
        )
        return self.z


class OutputEnd:
    """一个输出端：只拥有一个输出网格片块及其（可选的）标注。"""

    def __init__(self, wid: int, tile, n_batch: int, n_out: int,
                 dtype: torch.dtype,
                 label: Optional[torch.Tensor] = None,
                 mask: Optional[torch.Tensor] = None):
        self.wid = wid
        self.tile = tile
        self.label = label          # (N, Cout, tile.h, tile.w) 或 None（该片无标注）
        self.mask = mask            # bool，可广播到预测形状；None 且 label 存在表示全标注
        self.pred = torch.zeros((n_batch, n_out, tile.h, tile.w), dtype=dtype)
        self.gpred: Optional[torch.Tensor] = None
        self.local_sse: float = 0.0
        self.local_count: int = 0

    def labeled_mask(self, like: torch.Tensor) -> Optional[torch.Tensor]:
        if self.label is None:
            return None
        if self.mask is None:
            return torch.ones_like(like, dtype=torch.bool)
        m = self.mask
        if m.shape != like.shape:
            m = m.expand_as(like)
        return m.to(torch.bool)


# ---------------------------------------------------------------------------
# 总线与顺序
# ---------------------------------------------------------------------------

class Bus:
    """进程内消息总线；顺序由 ``order_mode/order_seed`` 决定，可复现。"""

    MODES = ("sorted", "reverse", "shuffle")

    def __init__(self, mode: str = "sorted", seed: int = 0):
        if mode not in self.MODES:
            raise ValueError(f"未知投递顺序 {mode!r}，可选 {self.MODES}")
        self.mode = mode
        self.seed = int(seed)

    def order_keys(self, msgs: Sequence) -> List[int]:
        idx = list(range(len(msgs)))
        if self.mode == "sorted":
            idx.sort(key=lambda k: (
                msgs[k].route.output_id, msgs[k].route.input_id,
                msgs[k].route.ra0, msgs[k].route.ca0))
        elif self.mode == "reverse":
            idx.sort(key=lambda k: (
                msgs[k].route.output_id, msgs[k].route.input_id,
                msgs[k].route.ra0, msgs[k].route.ca0), reverse=True)
        elif self.mode == "shuffle":
            rng = random.Random(self.seed)
            rng.shuffle(idx)
        return idx

    def deliver(self, msgs: Sequence, consumer) -> List[Tuple[int, int]]:
        """按选定顺序把消息投递给 consumer(msg)，返回实际 (from,to) 顺序。"""
        order = self.order_keys(msgs)
        arrival: List[Tuple[int, int]] = []
        for k in order:
            m = msgs[k]
            consumer(m)
            arrival.append((m.route.input_id, m.route.output_id))
        return arrival


# ---------------------------------------------------------------------------
# 训练器
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    loss: float
    sse: float
    labeled_count: int
    pred_tiles: Dict[int, torch.Tensor]
    gpred_tiles: Dict[int, torch.Tensor]
    input_grads: List[Tuple[int, object, torch.Tensor]]  # (input_id, Tile, gx 片块)
    kernel_grad_parts: List[Tuple[int, torch.Tensor]]
    grad_w: torch.Tensor
    routes: List[Route]
    seam_report: dict
    forward_arrival: List[Tuple[int, int]]
    backward_arrival: List[Tuple[int, int]]
    n_forward_messages: int
    n_backward_messages: int
    elapsed_s: float
    order_mode: str
    order_seed: int


class DistributedPatchTrainer:
    """用独立片块完成一次完整的前向 + MSE + 两类梯度。"""

    def __init__(self,
                 geom: ConvGeom,
                 in_part: Partition,
                 out_part: Partition,
                 x_patches: Dict[int, torch.Tensor],
                 w: torch.Tensor,
                 labels: Optional[Dict[int, Optional[torch.Tensor]]] = None,
                 masks: Optional[Dict[int, Optional[torch.Tensor]]] = None,
                 order_mode: str = "sorted",
                 order_seed: int = 0):
        self.geom = geom
        self.in_part = in_part
        self.out_part = out_part
        self.w = w
        self.labels = labels or {}
        self.masks = masks or {}
        self.bus_fwd = Bus(order_mode, order_seed)
        # 反向使用独立但可复现的顺序流，避免与前向种子耦合。
        self.bus_bwd = Bus(order_mode, order_seed + 100003)

        any_x = next(iter(x_patches.values()))
        self.dtype = any_x.dtype
        self.n_batch = int(any_x.shape[0])
        self.n_out = int(w.shape[0 + 1])  # w: (Cin, Cout, kH, kW)

        self.input_ends: List[InputEnd] = [
            InputEnd(t.tid, t, x_patches[t.tid]) for t in in_part.tiles
        ]
        self.output_ends: List[OutputEnd] = [
            OutputEnd(t.tid, t, self.n_batch, self.n_out, self.dtype,
                      label=self.labels.get(t.tid),
                      mask=self.masks.get(t.tid))
            for t in out_part.tiles
        ]
        self.routes: List[Route] = build_routes(in_part, out_part, geom)
        self._routes_by_input: Dict[int, List[Route]] = {t.tid: [] for t in in_part.tiles}
        self._routes_by_output: Dict[int, List[Route]] = {t.tid: [] for t in out_part.tiles}
        for r in self.routes:
            self._routes_by_input[r.input_id].append(r)
            self._routes_by_output[r.output_id].append(r)

        self.seam_report = seam_audit(self.routes, out_part)

    # -- 前向 -------------------------------------------------------------
    def _forward(self) -> List[ForwardMessage]:
        messages: List[ForwardMessage] = []
        for ie in self.input_ends:
            z = ie.forward_raw(self.w, self.geom)
            for r in self._routes_by_input[ie.wid]:
                part = z[:, :, r.ra0:r.ra1, r.ca0:r.ca1].detach()
                messages.append(ForwardMessage(r, part))

        def accumulate(m: ForwardMessage) -> None:
            oe = self.output_ends_by_id[m.route.output_id]
            r = m.route
            oe.pred[:, :, r.dr0:r.dr1, r.dc0:r.dc1] += m.tensor

        self.forward_arrival = self.bus_fwd.deliver(messages, accumulate)
        return messages

    @property
    def output_ends_by_id(self) -> Dict[int, OutputEnd]:
        return {oe.wid: oe for oe in self.output_ends}

    # -- 损失 -------------------------------------------------------------
    def _loss(self) -> Tuple[float, float, int]:
        total_sse = torch.zeros((), dtype=self.dtype)
        total_count = 0
        for oe in self.output_ends:
            m = oe.labeled_mask(oe.pred)
            if m is None:
                oe.local_sse = 0.0
                oe.local_count = 0
                continue
            diff = oe.pred - oe.label
            sse = (diff * diff * m.to(self.dtype)).sum()
            cnt = int(m.sum().item())
            oe.local_sse = float(sse.detach().double().item())
            oe.local_count = cnt
            total_sse = total_sse + sse
            total_count += cnt
        if total_count == 0:
            raise RuntimeError("全批没有任何已标注像素，无法计算全局 MSE")
        loss = float((total_sse / total_count).detach().double().item())
        return loss, float(total_sse.detach().double().item()), total_count

    # -- 反向 -------------------------------------------------------------
    def _backward(self, count: int) -> Tuple[List[Tuple[int, torch.Tensor]],
                                             List[Tuple[int, torch.Tensor]],
                                             torch.Tensor,
                                             List[Tuple[int, int]]]:
        grad_messages: List[GradientMessage] = []
        for oe in self.output_ends:
            m = oe.labeled_mask(oe.pred)
            if m is None:
                oe.gpred = torch.zeros_like(oe.pred)
                continue
            # dL/dP = 2(P-Y)*M / K，K 为全批已标注标量元素数。
            oe.gpred = (2.0 * (oe.pred - oe.label) * m.to(self.dtype)) / float(count)
            for r in self._routes_by_output[oe.wid]:
                g_slice = oe.gpred[:, :, r.dr0:r.dr1, r.dc0:r.dc1]
                grad_messages.append(GradientMessage(r, g_slice))

        g_raw_by_input: Dict[int, torch.Tensor] = {
            ie.wid: torch.zeros_like(ie.z) for ie in self.input_ends
        }

        def scatter_grad(gm: GradientMessage) -> None:
            r = gm.route
            gz = g_raw_by_input[r.input_id]
            gz[:, :, r.ra0:r.ra1, r.ca0:r.ca1] += gm.tensor

        backward_arrival = self.bus_bwd.deliver(grad_messages, scatter_grad)

        input_grads: List[Tuple[int, torch.Tensor]] = []
        kernel_parts: List[Tuple[int, torch.Tensor]] = []
        grad_w = torch.zeros_like(self.w)
        for ie in self.input_ends:
            gz = g_raw_by_input[ie.wid]
            assert ie.z is not None
            gx, gw = torch.autograd.grad(
                ie.z, (ie.x, self.w), grad_outputs=gz,
                retain_graph=False, allow_unused=False,
            )
            ie.g_raw = gz.detach()
            ie.local_grad = gx.detach()
            ie.kernel_grad_part = gw.detach()
            input_grads.append((ie.wid, ie.tile, ie.local_grad))
            kernel_parts.append((ie.wid, ie.kernel_grad_part))
            # 共享核梯度 = 各输入端片块贡献之和（按输入端 id 固定顺序）。
            grad_w = grad_w + ie.kernel_grad_part

        return input_grads, kernel_parts, grad_w.detach(), backward_arrival

    # -- 一次完整训练步 ---------------------------------------------------
    def run(self) -> TrainResult:
        t0 = time.perf_counter()
        self._forward()
        loss, sse, count = self._loss()
        input_grads, kernel_parts, grad_w, bwd_arrival = self._backward(count)
        elapsed = time.perf_counter() - t0
        return TrainResult(
            loss=loss, sse=sse, labeled_count=count,
            pred_tiles={oe.wid: oe.pred.detach().clone() for oe in self.output_ends},
            gpred_tiles={oe.wid: oe.gpred.detach().clone() if oe.gpred is not None
                         else torch.zeros_like(oe.pred) for oe in self.output_ends},
            input_grads=input_grads,
            kernel_grad_parts=kernel_parts,
            grad_w=grad_w,
            routes=list(self.routes),
            seam_report=self.seam_report,
            forward_arrival=self.forward_arrival,
            backward_arrival=bwd_arrival,
            n_forward_messages=len(self.routes),
            n_backward_messages=len(self.routes),
            elapsed_s=elapsed,
            order_mode=self.bus_fwd.mode,
            order_seed=self.bus_fwd.seed,
        )


# ---------------------------------------------------------------------------
# 结果拼装（验证端按原图位置核对用；训练协议本身不集中原始数据）
# ---------------------------------------------------------------------------

def stitch_prediction(result: TrainResult, out_part: Partition,
                      n_batch: int, n_out: int, dtype: torch.dtype) -> torch.Tensor:
    """把各输出端的完整预测片块按原图位置拼回整图（仅验证器使用）。"""
    full = torch.zeros((n_batch, n_out, out_part.grid_h, out_part.grid_w), dtype=dtype)
    for t in out_part.tiles:
        full[:, :, t.r0:t.r1, t.c0:t.c1] = result.pred_tiles[t.tid]
    return full


def stitch_input_gradients(result: TrainResult, in_part: Partition,
                           n_batch: int, n_in: int, dtype: torch.dtype) -> torch.Tensor:
    """把各输入端交回的本地梯度按原图位置拼回完整输入梯度（仅验证器使用）。"""
    full = torch.zeros((n_batch, n_in, in_part.grid_h, in_part.grid_w), dtype=dtype)
    for wid, tile, gx in result.input_grads:
        assert wid == tile.tid
        full[:, :, tile.r0:tile.r1, tile.c0:tile.c1] = gx
    return full
