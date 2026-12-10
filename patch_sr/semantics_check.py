"""PyTorch 转置卷积语义的独立自检（秒级，无分片矩阵）。

核对三件事：
1. 手算已知用例（1x1 输入、3x3 核、stride=1、padding=1 只取中心抽头）；
2. 每个验证用例的输出尺寸满足 PyTorch 公开公式；
3. “padding=0 原始散射画布 + 四周裁剪 p”与带 padding 的
   ``F.conv_transpose2d`` 在 float64 下逐位一致（本环境 CPU 路径）。

运行：``.venv/bin/python -m patch_sr.semantics_check``
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from patch_sr.cases import all_specs  # noqa: E402


def check_known_tap() -> None:
    x = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    w = torch.arange(1, 10, dtype=torch.float64).reshape(1, 1, 3, 3)
    y = F.conv_transpose2d(x, w, stride=1, padding=1)
    assert tuple(y.shape) == (1, 1, 1, 1), y.shape
    assert float(y.item()) == 5.0, y.item()
    # padding=0 的原始画布为 3x3，裁剪 [1:2,1:2] 即中心抽头。
    z = F.conv_transpose2d(x, w, stride=1, padding=0)
    assert float(z[0, 0, 1, 1]) == 5.0
    print("  [ok] 手算中心抽头用例：ConvTranspose2d(1x1, k=3, s=1, p=1) = w[1,1] = 5")


def check_shapes_and_raw_crop() -> None:
    for spec in all_specs():
        geom = spec.geom
        h_out, w_out = geom.out_size(spec.h_in, spec.w_in)
        assert (h_out, w_out) == (spec.h_out, spec.w_out)
        gen = torch.Generator(device="cpu").manual_seed(spec.seed + 777)
        x = torch.randn(spec.n_batch, spec.c_in, spec.h_in, spec.w_in,
                        generator=gen, dtype=torch.float64)
        w = torch.randn(spec.c_in, spec.c_out, geom.kH, geom.kW,
                        generator=gen, dtype=torch.float64)
        y_padded = F.conv_transpose2d(
            x, w, stride=(geom.sh, geom.sw), padding=(geom.ph, geom.pw),
            dilation=(geom.dH, geom.dW), output_padding=(geom.opH, geom.opW))
        assert tuple(y_padded.shape[2:]) == (h_out, w_out), (spec.case_id, y_padded.shape)
        z_raw = F.conv_transpose2d(
            x, w, stride=(geom.sh, geom.sw), padding=0,
            dilation=(geom.dH, geom.dW), output_padding=(0, 0))
        rh, rw = geom.raw_size(spec.h_in, spec.w_in)
        assert tuple(z_raw.shape[2:]) == (rh, rw)
        y_crop = z_raw[:, :, geom.ph:geom.ph + h_out, geom.pw:geom.pw + w_out]
        diff = (y_crop - y_padded).abs().max().item()
        bitwise = torch.equal(y_crop, y_padded)
        print(f"  [ok] {spec.case_id:28s} out={h_out}x{w_out} raw={rh}x{rw} "
              f"raw-crop max|Δ|={diff:.2e} bitwise={bitwise}")
        assert diff <= 0.0 or diff <= 1e-12


def main() -> int:
    print(f"[semantics] torch={torch.__version__}")
    check_known_tap()
    check_shapes_and_raw_crop()
    print("[semantics] 全部语义自检通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
