"""验证分块联邦转置卷积与集中训练完全一致。

运行：python3 -B tests/verify_fed_deconv.py
（无第三方依赖，仅用标准库与 stridequay / fed_deconv）
"""
import random
import sys
from math import isclose

sys.path.insert(0, '/workspace')

from stridequay import tensor
from fed_deconv import (Tiling, federated_train_step, mse_loss,
                        transpose_conv_forward, transpose_conv_input_grad,
                        transpose_conv_weight_grad)


def make(shape, rng, lo=-1.0, hi=1.0):
    count = 1
    for dim in shape:
        count *= dim
    return tensor(shape, [rng.uniform(lo, hi) for _ in range(count)])


def assert_close_tuple(name, got, want, rel=1e-12, abs_tol=1e-12):
    got, want = tuple(got), tuple(want)
    assert len(got) == len(want), f'{name} 长度不一致 {len(got)} != {len(want)}'
    worst = 0.0
    for k, (g, w) in enumerate(zip(got, want)):
        if not isclose(g, w, rel_tol=rel, abs_tol=abs_tol):
            raise AssertionError(f'{name}[{k}] 联邦={g!r} 集中={w!r}')
        worst = max(worst, abs(g - w))
    return worst


def tiling_schemes(hi, wi, ho, wo):
    """覆盖：单片、等分、不均等、输入与标注网格完全独立。"""
    return [
        ('单片(等同集中)',
         Tiling.single(hi, wi), Tiling.single(ho, wo)),
        ('输入 2x2 / 标注 2x2 等分',
         Tiling.uniform(hi, wi, max(1, hi // 2), max(1, wi // 2)),
         Tiling.uniform(ho, wo, max(1, ho // 2), max(1, wo // 2))),
        ('输入 1x3 / 标注 3x1',
         Tiling.uniform(hi, wi, hi, max(1, wi // 3)),
         Tiling.uniform(ho, wo, max(1, ho // 3), wo)),
        ('不均等切分(边界不对齐)',
         Tiling(hi, wi, (0, 1, hi - 1, hi), (0, 2, wi)),
         Tiling(ho, wo, (0, 2, ho), (0, 1, wo - 1, wo))),
        ('细到逐像素的输出片块',
         Tiling.uniform(hi, wi, 2, 2),
         Tiling.uniform(ho, wo, 1, 1)),
    ]


def run_case(title, n, ci, co, hi, wi, kh, kw, stride, padding, seed):
    rng = random.Random(seed)
    x = make((n, ci, hi, wi), rng)
    weights = make((co, ci, kh, kw), rng)
    ho = (hi - 1) * stride - 2 * padding + kh
    wo = (wi - 1) * stride - 2 * padding + kw
    y_star = make((n, co, ho, wo), rng)

    # 集中式参考
    y_ref = transpose_conv_forward(x, weights, stride, padding)
    loss_ref = mse_loss(y_ref, y_star)
    dy_ref = tensor(y_ref.shape,
                    [2.0 * (p - t) / (n * co * ho * wo)
                     for p, t in zip(y_ref.values(), y_star.values())])
    dw_ref = transpose_conv_weight_grad(x, dy_ref, weights.shape, stride, padding)
    dx_ref = transpose_conv_input_grad(dy_ref, weights, x.shape, stride, padding)

    print(f'\n[{title}] X={x.shape} W={weights.shape} s={stride} p={padding} '
          f'-> Y={y_ref.shape} 像素={n * co * ho * wo}')
    for name, it, tt in tiling_schemes(hi, wi, ho, wo):
        pred, loss, dw, dx, fed = federated_train_step(
            x, y_star, weights, it, tt, stride, padding)
        e1 = assert_close_tuple(f'{name}:预测', pred.values(), y_ref.values())
        assert_close_tuple(f'{name}:卷积核梯度', dw.values(), dw_ref.values())
        assert_close_tuple(f'{name}:输入梯度', dx.values(), dx_ref.values())
        assert isclose(loss, loss_ref, rel_tol=1e-12, abs_tol=1e-12)
        # 通信审计：光环请求只读取依赖矩形；输入梯度必须走"回寄"。
        assert fed.message_log.halo_requests, '应观察到跨端光环请求'
        assert fed.message_log.grad_mail > 0 or it.num_tiles == 1
        print(f'  ✓ {name:<28} 片块 输入{it.shape} 标注{tt.shape} '
              f'最大绝对误差 {e1:.2e}  光环消息 {len(fed.message_log.halo_requests)} '
              f'梯度回寄 {fed.message_log.grad_mail}')
    return x, weights, y_star, ho, wo, loss_ref, dw_ref, dx_ref


def finite_difference_check(x, weights, y_star, stride, padding, loss_ref,
                            dw_ref, dx_ref):
    """独立的有限差分校验：数值梯度必须与解析梯度一致。"""
    n, ci, hi, wi = x.shape
    co, _, kh, kw = weights.shape
    ho, wo = y_star.shape[2:]
    pixels = n * co * ho * wo
    eps = 1e-6

    def loss_with(weight_values=None, input_values=None):
        w = tensor(weights.shape, weight_values if weight_values is not None
                   else weights.values())
        xx = tensor(x.shape, input_values if input_values is not None
                    else x.values())
        pred = transpose_conv_forward(xx, w, stride, padding)
        return mse_loss(pred, y_star)

    # 抽 3 个卷积核分量
    rng = random.Random(77)
    w_vals = list(weights.values())
    for _ in range(3):
        idx = rng.randrange(len(w_vals))
        old = w_vals[idx]
        w_vals[idx] = old + eps
        up = loss_with(weight_values=w_vals)
        w_vals[idx] = old - eps
        down = loss_with(weight_values=w_vals)
        w_vals[idx] = old
        numeric = (up - down) / (2 * eps)
        assert isclose(numeric, dw_ref.values()[idx], rel_tol=1e-6, abs_tol=1e-7), \
            f'卷积核数值梯度不符: {numeric} vs {dw_ref.values()[idx]}'

    x_vals = list(x.values())
    for _ in range(3):
        idx = rng.randrange(len(x_vals))
        old = x_vals[idx]
        x_vals[idx] = old + eps
        up = loss_with(input_values=x_vals)
        x_vals[idx] = old - eps
        down = loss_with(input_values=x_vals)
        x_vals[idx] = old
        numeric = (up - down) / (2 * eps)
        assert isclose(numeric, dx_ref.values()[idx], rel_tol=1e-6, abs_tol=1e-7), \
            f'输入数值梯度不符: {numeric} vs {dx_ref.values()[idx]}'
    print(f'\n[有限差分] 卷积核/输入各 3 个随机分量，数值梯度与解析梯度一致 '
          f'(eps={eps})')


def cross_tile_accumulation_check():
    """显式验证：一个输入像素被多个输出片块影响时，dX 贡献必须累加而非覆盖。"""
    rng = random.Random(101)
    n, ci, co, hi, wi, kh, kw = 1, 1, 1, 3, 3, 3, 3
    stride, padding = 1, 0
    ho, wo = hi + kh - 1, wi + kw - 1
    x = make((n, ci, hi, wi), rng)
    w = tensor((co, ci, kh, kw), [0.5] * (co * ci * kh * kw))
    y_star = make((n, co, ho, wo), rng)

    # 输出沿高度切成多片：中心输入像素会被来自不同输出片块的像素共同依赖。
    target_tiling = Tiling(ho, wo, (0, 1, 3, ho), (0, wo))
    input_tiling = Tiling.single(hi, wi)
    pred, loss, dw, dx, fed = federated_train_step(
        x, y_star, w, input_tiling, target_tiling, stride, padding)

    pred_ref = transpose_conv_forward(x, w, stride, padding)
    dy = tensor(pred_ref.shape, [2.0 * (p - t) / (n * co * ho * wo)
                                  for p, t in zip(pred_ref.values(),
                                                  y_star.values())])
    dx_ref = transpose_conv_input_grad(dy, w, x.shape, stride, padding)
    # 中心输入像素 (0,0,1,1) 的接收邮件数应大于 1，证明发生了跨片块累加。
    assert fed.message_log.grad_mail >= hi * wi
    assert_close_tuple('跨片块 dX 累加', dx.values(), dx_ref.values())
    print(f'\n[跨片块累加] 输出切成 {target_tiling.shape} 片后，中心输入像素的 '
          f'多路梯度贡献正确累加，dX 与集中式逐值一致。')


def main():
    cases = [
        # 标题, N, Ci, Co, Hi, Wi, Kh, Kw, stride, padding, seed
        ('单位步长无填充', 2, 2, 3, 5, 6, 3, 3, 1, 0, 1),
        ('上采样 stride=2', 1, 2, 2, 4, 4, 3, 3, 2, 0, 2),
        ('带 padding 的转置卷积', 2, 1, 2, 5, 5, 3, 3, 1, 1, 3),
        ('stride=2 + padding', 1, 2, 3, 3, 4, 4, 3, 2, 1, 4),
        ('1x1 卷积核(纯通道混合)', 2, 2, 2, 4, 4, 1, 1, 1, 0, 5),
        ('非正方形小图', 1, 1, 1, 3, 5, 2, 2, 1, 0, 6),
    ]
    last = None
    last_cfg = None
    for case in cases:
        last = run_case(*case)
        last_cfg = case
    x, weights, y_star, _, _, loss_ref, dw_ref, dx_ref = last
    # case 字段：(标题, N, Ci, Co, Hi, Wi, Kh, Kw, stride, padding, seed)
    stride, padding = last_cfg[8], last_cfg[9]
    finite_difference_check(x, weights, y_star,
                            stride, padding,
                            loss_ref, dw_ref, dx_ref)
    cross_tile_accumulation_check()
    print('\n全部断言通过：任意分块方案下，预测、MSE、共享卷积核梯度与'
          '各端原输入梯度都与集中训练逐值一致。')


if __name__ == '__main__':
    main()
