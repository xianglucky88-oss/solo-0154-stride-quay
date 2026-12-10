"""逐项对齐误差与判定门限。

判定遵循任务口径：每个元素满足
``|a-b| <= 1e-8`` 或 ``|a-b| / max(|b|, 0) <= 1e-6`` 即视为对齐；
另报告 ``torch.allclose`` 风格的组合门限作为参考。所有比较在 float64 下进行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

ATOL = 1e-8
RTOL = 1e-6


@dataclass
class CompareReport:
    n_elements: int
    max_abs_err: float
    max_rel_err_on_nonzero: float
    n_abs_fail: int          # 绝对误差超过 ATOL 的元素数
    n_or_fail: int            # 既不满足绝对门限也不满足相对门限的元素数
    worst_abs_index: tuple
    worst_rel_index: tuple
    allclose: bool
    passed: bool

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_elements": self.n_elements,
            "max_abs_err": self.max_abs_err,
            "max_rel_err_on_nonzero": self.max_rel_err_on_nonzero,
            "n_abs_fail": self.n_abs_fail,
            "n_or_fail": self.n_or_fail,
            "worst_abs_index": list(self.worst_abs_index),
            "worst_rel_index": list(self.worst_rel_index),
            "allclose_atol_rtol": self.allclose,
            "passed_or_gate": self.passed,
            "atol": ATOL,
            "rtol": RTOL,
        }


def compare_tensors(a: torch.Tensor, b: torch.Tensor,
                   atol: float = ATOL, rtol: float = RTOL) -> CompareReport:
    """逐元素比较两个同形张量，返回完整实测对照。"""
    if a.shape != b.shape:
        raise ValueError(f"形状不一致: {tuple(a.shape)} vs {tuple(b.shape)}")
    a64 = a.detach().double().cpu()
    b64 = b.detach().double().cpu()
    err = (a64 - b64).abs()
    n = int(err.numel())
    max_abs = float(err.max().item())
    wa = tuple(int(x) for x in torch.unravel_index(err.argmax(), err.shape))

    nonzero = b64.abs() > 0
    if bool(nonzero.any()):
        rel = err[nonzero] / b64[nonzero].abs()
        max_rel = float(rel.max().item())
        # 相对误差最大的全局索引（在 nonzero 子集上 argmax 后映射回原形状）。
        rel_full = torch.where(nonzero, err / b64.abs().clamp_min(1e-300),
                               torch.zeros_like(err))
        wr = tuple(int(x) for x in torch.unravel_index(rel_full.argmax(), rel_full.shape))
    else:
        max_rel = 0.0
        wr = wa

    abs_ok = err <= atol
    rel_ok = err <= rtol * b64.abs()
    or_ok = abs_ok | rel_ok
    n_or_fail = int((~or_ok).sum().item())
    n_abs_fail = int((~abs_ok).sum().item())
    allclose = bool(torch.allclose(a64, b64, atol=atol, rtol=rtol))
    return CompareReport(
        n_elements=n,
        max_abs_err=max_abs,
        max_rel_err_on_nonzero=max_rel,
        n_abs_fail=n_abs_fail,
        n_or_fail=n_or_fail,
        worst_abs_index=wa,
        worst_rel_index=wr,
        allclose=allclose,
        passed=(n_or_fail == 0),
    )


def compare_scalar(a: float, b: float, atol: float = ATOL, rtol: float = RTOL) -> Dict[str, object]:
    """标量（损失）对照，使用同一 OR 门限。"""
    err = abs(float(a) - float(b))
    rel = err / abs(float(b)) if b != 0.0 else (0.0 if err == 0.0 else float("inf"))
    passed = err <= atol or (b != 0.0 and err <= rtol * abs(float(b)))
    return {
        "distributed": float(a),
        "reference": float(b),
        "abs_err": err,
        "rel_err": rel,
        "passed_or_gate": bool(passed),
        "atol": atol,
        "rtol": rtol,
    }
