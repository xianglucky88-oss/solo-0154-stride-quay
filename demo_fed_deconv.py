"""端到端演示：同一批数据在三种不同分块方式下训练一步，结果完全一致。

运行：python3 -B demo_fed_deconv.py
"""
import random
import sys

sys.path.insert(0, '/workspace')

from stridequay import tensor
from fed_deconv import (Tiling, federated_train_step, mse_loss,
                        transpose_conv_forward, transpose_conv_input_grad,
                        transpose_conv_weight_grad)


def main():
    rng = random.Random(42)
    n, ci, co, hi, wi, kh, kw, stride, padding = 1, 2, 2, 4, 4, 3, 3, 2, 1
    ho = (hi - 1) * stride - 2 * padding + kh
    wo = (wi - 1) * stride - 2 * padding + kw
    pixels = n * co * ho * wo

    x = tensor((n, ci, hi, wi), [rng.uniform(-1, 1) for _ in range(n * ci * hi * wi)])
    w = tensor((co, ci, kh, kw), [rng.uniform(-1, 1) for _ in range(co * ci * kh * kw)])
    y = tensor((n, co, ho, wo), [rng.uniform(-1, 1) for _ in range(pixels)])

    # 集中式基线
    pred0 = transpose_conv_forward(x, w, stride, padding)
    loss0 = mse_loss(pred0, y)
    dy = tensor(pred0.shape, [2.0 * (p - t) / pixels
                               for p, t in zip(pred0.values(), y.values())])
    dw0 = transpose_conv_weight_grad(x, dy, w.shape, stride, padding)
    dx0 = transpose_conv_input_grad(dy, w, x.shape, stride, padding)

    schemes = [
        ('集中式(单片)', Tiling.single(hi, wi), Tiling.single(ho, wo)),
        ('输入 2x1 / 标注 1x2',
         Tiling.uniform(hi, wi, 2, wi), Tiling.uniform(ho, wo, ho, 2)),
        ('输入 1x2 / 标注 2x2(边界错开)',
         Tiling.uniform(hi, wi, hi, 2), Tiling(ho, wo, (0, 3, ho), (0, 2, wo))),
    ]
    print(f'输入 X={x.shape}  标注 Y*={y.shape}  卷积核 W={w.shape}  '
          f'stride={stride} padding={padding}')
    for name, it, tt in schemes:
        pred, loss, dw, dx, fed = federated_train_step(
            x, y, w, it, tt, stride, padding)
        same_pred = pred.values() == pred0.values()
        same_dw = dw.values() == dw0.values()
        same_dx = dx.values() == dx0.values()
        print(f'\n{name}:')
        print(f'  预测逐位相同      = {same_pred}   损失 = {loss:.12f} '
              f'(基线 {loss0:.12f})')
        print(f'  共享卷积核梯度相同 = {same_dw}')
        print(f'  各端原输入梯度相同 = {same_dx}')
        print(f'  通信: 光环请求 {len(fed.message_log.halo_requests)} 次, '
              f'输入梯度回寄 {fed.message_log.grad_mail} 条 '
              f'(输入始终留在所属端)')
    print('\n结论：分块方式只改变通信路径，不改变预测、MSE、dW 与 dX。')


if __name__ == '__main__':
    main()
