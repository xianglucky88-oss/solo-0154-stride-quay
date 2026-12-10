"""patch_sr：独立片块上的二维单组转置卷积训练与双精度整图对照验证。

公开入口：

* :class:`patch_sr.geometry.ConvGeom` / :func:`patch_sr.geometry.make_partition`
  / :func:`patch_sr.geometry.build_routes`：PyTorch 语义几何与路由；
* :class:`patch_sr.engine.DistributedPatchTrainer`：各端用手上片块完成
  前向、全局 MSE、共享核梯度与按原图位置的本地输入梯度；
* :func:`patch_sr.reference.full_image_reference`：独立双精度整图参考；
* :mod:`patch_sr.verify`：可复跑的全矩阵对照与报告生成。
"""

from .geometry import (
    ConvGeom,
    Partition,
    Tile,
    Route,
    make_partition,
    build_routes,
    seam_audit,
)
from .engine import (
    DistributedPatchTrainer,
    InputEnd,
    OutputEnd,
    Bus,
    TrainResult,
    stitch_prediction,
    stitch_input_gradients,
)
from .reference import FullReference, full_image_reference
from .metrics import CompareReport, compare_tensors, compare_scalar, ATOL, RTOL

__all__ = [
    "ConvGeom", "Partition", "Tile", "Route", "make_partition", "build_routes",
    "seam_audit",
    "DistributedPatchTrainer", "InputEnd", "OutputEnd", "Bus", "TrainResult",
    "stitch_prediction", "stitch_input_gradients",
    "FullReference", "full_image_reference",
    "CompareReport", "compare_tensors", "compare_scalar", "ATOL", "RTOL",
]

__version__ = "1.0.0"
