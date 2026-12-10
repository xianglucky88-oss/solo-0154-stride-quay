"""独立的双精度整图参考实现。

完全不经过分片/路由代码：直接在完整的 NCHW 输入与完整卷积核上调用
PyTorch 公开的 ``F.conv_transpose2d``（给定 stride/padding，无偏置，
dilation=1，output_padding=0），再按与分片路径相同的全局 MSE 约定
（``SSE / K``，K 为掩码覆盖的标量元素数）做一次 autograd 反传，
得到整图预测、全批损失、完整输入梯度与共享核梯度。

该参考是验证基准；分片引擎只允许使用同一个 PyTorch 基础算子处理
“片块级 padding=0 原始散射”，两条代码路径相互独立。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .geometry import ConvGeom


@dataclass
class FullReference:
    pred: torch.Tensor       # (N, Cout, Hout, Wout) float64
    loss: float
    sse: float
    labeled_count: int
    grad_x: torch.Tensor     # (N, Cin, Hin, Win) float64
    grad_w: torch.Tensor     # (Cin, Cout, kH, kW) float64
    out_shape: tuple


def _normalize_mask(mask: Optional[torch.Tensor], pred: torch.Tensor) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask.to(dtype=torch.bool)
    if m.shape != pred.shape:
        m = m.expand_as(pred)
    return m


def full_image_reference(geom: ConvGeom,
                         x0: torch.Tensor,
                         w0: torch.Tensor,
                         label: torch.Tensor,
                         mask: Optional[torch.Tensor] = None) -> FullReference:
    """在完整整图上计算参考前向、全局 MSE 与两类梯度（float64）。"""
    if x0.dtype != torch.float64 or w0.dtype != torch.float64:
        raise ValueError("参考实现要求 float64 输入与核")
    x = x0.detach().clone().to(torch.float64).requires_grad_(True)
    w = w0.detach().clone().to(torch.float64).requires_grad_(True)
    label64 = label.detach().to(torch.float64)

    pred = F.conv_transpose2d(
        x, w,
        stride=(geom.sh, geom.sw),
        padding=(geom.ph, geom.pw),
        dilation=(geom.dH, geom.dW),
        output_padding=(geom.opH, geom.opW),
        groups=1,
        bias=None,
    )
    expected_hw = geom.out_size(int(x.shape[2]), int(x.shape[3]))
    got_hw = (int(pred.shape[2]), int(pred.shape[3]))
    if got_hw != expected_hw:
        raise AssertionError(f"输出尺寸违反 PyTorch 公式: got {got_hw}, expected {expected_hw}")
    if tuple(pred.shape[:2]) != (int(x.shape[0]), int(w.shape[1])):
        raise AssertionError("输出通道或批维错误")

    m = _normalize_mask(mask, pred)
    if m is None:
        m = torch.ones_like(pred, dtype=torch.bool)
    diff = pred - label64
    sse_t = (diff * diff * m.to(torch.float64)).sum()
    count = int(m.sum().item())
    if count == 0:
        raise RuntimeError("参考路径中没有已标注像素")
    loss_t = sse_t / float(count)

    grad_x, grad_w = torch.autograd.grad(loss_t, (x, w))
    return FullReference(
        pred=pred.detach(),
        loss=float(loss_t.detach().item()),
        sse=float(sse_t.detach().item()),
        labeled_count=count,
        grad_x=grad_x.detach(),
        grad_w=grad_w.detach(),
        out_shape=got_hw,
    )
