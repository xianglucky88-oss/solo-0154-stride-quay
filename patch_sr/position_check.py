"""按原图位置核对 artifact 中的预测与输入梯度。

子命令：

* ``worst <artifact.pt>``：打印四类对照的最大误差位置与接缝统计；
* ``pred <artifact.pt> --n N --c C --y Y --x X``：核对**原图输出坐标**
  (N,Cout,Y,X) 处的分片预测 vs 整图参考；
* ``gx   <artifact.pt> --n N --c C --y Y --x X``：核对**原图输入坐标**
  (N,Cin,Y,X) 处的本地输入梯度拼回值 vs 整图参考；
* ``gw   <artifact.pt> --c0 Ci --c1 Co --kH KH --kW KW``：核对共享核
  单个元素的梯度。

artifact 由 ``patch_sr.verify`` 写出（headline 或失败包 bundle.pt），
内含 ``dist_pred/ref_pred/dist_grad_x/ref_grad_x/dist_grad_w/ref_grad_w``
以及分区坐标，因此所有查询都按原图位置解释。
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402


def _load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _show_point(name: str, dist: torch.Tensor, ref: torch.Tensor, idx: tuple) -> None:
    d = float(dist[idx].double().item())
    r = float(ref[idx].double().item())
    err = abs(d - r)
    rel = err / abs(r) if r != 0 else float("inf")
    print(f"{name} 索引{tuple(idx)}: distributed={d!r}  reference={r!r}")
    print(f"  abs_err={err:.12e}  rel_err={rel:.12e}  "
          f"gate(abs<=1e-8 or rel<=1e-6)={'PASS' if err <= 1e-8 or rel <= 1e-6 else 'FAIL'}")


def cmd_worst(b: dict) -> None:
    for key_d, key_r, label in [
        ("dist_pred", "ref_pred", "预测 (输出原图坐标)"),
        ("dist_grad_x", "ref_grad_x", "输入梯度 (输入原图坐标)"),
        ("dist_grad_w", "ref_grad_w", "共享核梯度"),
    ]:
        d, r = b[key_d].double(), b[key_r].double()
        err = (d - r).abs()
        i = tuple(int(x) for x in torch.unravel_index(err.argmax(), err.shape))
        rel = err[i] / max(abs(float(r[i])), 1e-300)
        print(f"[{label}] shape={tuple(d.shape)} max_abs={float(err.max()):.6e} "
              f"at {i} (dist={float(d[i]):.10g}, ref={float(r[i]):.10g}, rel={float(rel):.3e})")
    seam = b.get("seam") or {}
    print(f"[接缝] 被>=2输入片块覆盖的输出单元数={seam.get('seam_cells_ge2')} "
          f"最大路由覆盖={seam.get('max_route_cover')}")
    print("[路由到达顺序] forward:", b.get("forward_arrival"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="按原图位置核对分片对照张量")
    sub = p.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("worst")
    pw.add_argument("artifact")

    pp = sub.add_parser("pred")
    pp.add_argument("artifact")
    pp.add_argument("--n", type=int, required=True)
    pp.add_argument("--c", type=int, required=True)
    pp.add_argument("--y", type=int, required=True)
    pp.add_argument("--x", type=int, required=True)

    pg = sub.add_parser("gx")
    pg.add_argument("artifact")
    pg.add_argument("--n", type=int, required=True)
    pg.add_argument("--c", type=int, required=True)
    pg.add_argument("--y", type=int, required=True)
    pg.add_argument("--x", type=int, required=True)

    pkw = sub.add_parser("gw")
    pkw.add_argument("artifact")
    pkw.add_argument("--c0", type=int, required=True)
    pkw.add_argument("--c1", type=int, required=True)
    pkw.add_argument("--kH", type=int, required=True)
    pkw.add_argument("--kW", type=int, required=True)

    args = p.parse_args(argv)
    b = _load(args.artifact)
    print(f"artifact: {args.artifact}  case={b.get('case_id')} variant={b.get('variant_id')}")

    if args.cmd == "worst":
        cmd_worst(b)
    elif args.cmd == "pred":
        _show_point("pred", b["dist_pred"], b["ref_pred"], (args.n, args.c, args.y, args.x))
    elif args.cmd == "gx":
        _show_point("gx", b["dist_grad_x"], b["ref_grad_x"], (args.n, args.c, args.y, args.x))
    elif args.cmd == "gw":
        _show_point("gw", b["dist_grad_w"], b["ref_grad_w"],
                    (args.c0, args.c1, args.kH, args.kW))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
