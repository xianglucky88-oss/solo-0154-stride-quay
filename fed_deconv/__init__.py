"""分块保管数据上的转置卷积联邦训练（基于 stridequay 公开张量 API）。

公开入口：
- transpose_conv_forward / transpose_conv_weight_grad / transpose_conv_input_grad
- Tiling、Federation、federated_train_step、split_tiles、assemble_tiles
"""
from .conv import (transpose_conv_forward, transpose_conv_input_grad,
                   transpose_conv_weight_grad, mse_loss, mse_grad)
from .tiling import Tiling
from .federation import (Federation, federated_train_step, split_tiles,
                         assemble_tiles)

__all__ = [
    'transpose_conv_forward', 'transpose_conv_weight_grad',
    'transpose_conv_input_grad', 'mse_loss', 'mse_grad',
    'Tiling', 'Federation', 'federated_train_step',
    'split_tiles', 'assemble_tiles',
]
