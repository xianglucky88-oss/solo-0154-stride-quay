"""集中式参考实现：二维转置卷积的前向与两路反向，以及批 MSE。

约定（与 PyTorch ``ConvTranspose2d`` 一致，bias=False）：
    X: (N, Ci, Hi, Wi)
    W: (Co, Ci, Kh, Kw)
    Y: (N, Co, Ho, Wo)，Ho = (Hi - 1) * s - 2p + Kh
    Y[n, co, i, j] =
        sum_{ci,u,v} W[co, ci, u, v] * X[n, ci, s*i - p + u, s*j - p + v]
其中越界的输入位置贡献为 0。

三个量都给出封闭实现，联邦版本只需把同一组求和按"输出片块/输入片块"的
归属切开、再把跨边界的累加项通过消息汇合，结果在数学上与此处完全相同。
"""
from math import fsum

from stridequay import map_binary, sum_axis, tensor
from stridequay.coordinates import coordinates


def _output_shape(in_shape, kernel, stride, padding):
    n, ci, hi, wi = in_shape
    kh, kw = kernel
    ho = (hi - 1) * stride - 2 * padding + kh
    wo = (wi - 1) * stride - 2 * padding + kw
    return n, ci, hi, wi, ho, wo, kh, kw


def transpose_conv_forward(inputs, weights, stride=1, padding=0):
    """整图转置卷积，返回 (N, Co, Ho, Wo) 张量。"""
    n, ci, hi, wi, ho, wo, kh, kw = _output_shape(inputs.shape,
                                                  weights.shape[2:], stride, padding)
    co = weights.shape[0]
    if weights.shape[1] != ci:
        raise ValueError('权重输入通道与输入张量不一致')
    values = []
    for b in range(n):
        for o in range(co):
            for i in range(ho):
                for j in range(wo):
                    terms = []
                    for c in range(ci):
                        for u in range(kh):
                            ai = stride * i - padding + u
                            if not 0 <= ai < hi:
                                continue
                            for v in range(kw):
                                aj = stride * j - padding + v
                                if not 0 <= aj < wi:
                                    continue
                                terms.append(weights.at(o, c, u, v)
                                             * inputs.at(b, c, ai, aj))
                    values.append(fsum(terms))
    return tensor((n, co, ho, wo), values)


def transpose_conv_weight_grad(inputs, grad_outputs, weights_shape,
                               stride=1, padding=0):
    """共享卷积核梯度 dW[co,ci,u,v] = sum_{n,i,j} dY[n,co,i,j] X[n,ci,a_i,a_j]。"""
    n, ci, hi, wi, ho, wo, kh, kw = _output_shape(
        inputs.shape, weights_shape[2:], stride, padding)
    co = weights_shape[0]
    dw = [[[[0.0 for _ in range(kw)] for _ in range(kh)]
           for _ in range(ci)] for _ in range(co)]
    for b in range(n):
        for o in range(co):
            for i in range(ho):
                for j in range(wo):
                    gy = grad_outputs.at(b, o, i, j)
                    if gy == 0.0:
                        continue
                    for c in range(ci):
                        for u in range(kh):
                            ai = stride * i - padding + u
                            if not 0 <= ai < hi:
                                continue
                            for v in range(kw):
                                aj = stride * j - padding + v
                                if not 0 <= aj < wi:
                                    continue
                                dw[o][c][u][v] += gy * inputs.at(b, c, ai, aj)
    values = [dw[o][c][u][v] for o in range(co) for c in range(ci)
              for u in range(kh) for v in range(kw)]
    return tensor((co, ci, kh, kw), values)


def transpose_conv_input_grad(grad_outputs, weights, in_shape,
                              stride=1, padding=0):
    """输入梯度 dX[n,ci,a,b] = sum_{co,u,v} W[co,ci,u,v] dY[n,co,i,j]。

    其中 i, j 满足 a = s*i - p + u、b = s*j - p + v，即
    i = (a + p - u) / s，需要整除且落在输出范围内。
    """
    n, ci, hi, wi, ho, wo, kh, kw = _output_shape(
        in_shape, weights.shape[2:], stride, padding)
    co = weights.shape[0]
    dx = [[[[0.0 for _ in range(wi)] for _ in range(hi)]
           for _ in range(ci)] for _ in range(n)]
    for b in range(n):
        for c in range(ci):
            for a in range(hi):
                for z in range(wi):
                    terms = []
                    for o in range(co):
                        for u in range(kh):
                            num_i = a + padding - u
                            if num_i % stride != 0:
                                continue
                            i = num_i // stride
                            if not 0 <= i < ho:
                                continue
                            for v in range(kw):
                                num_j = z + padding - v
                                if num_j % stride != 0:
                                    continue
                                j = num_j // stride
                                if not 0 <= j < wo:
                                    continue
                                terms.append(weights.at(o, c, u, v)
                                             * grad_outputs.at(b, o, i, j))
                    dx[b][c][a][z] = fsum(terms)
    values = [dx[b][c][a][z] for b in range(n) for c in range(ci)
              for a in range(hi) for z in range(wi)]
    return tensor((n, ci, hi, wi), values)


def mse_loss(predictions, targets):
    """全批已标注像素的平均平方误差：sum((P-T)^2) / 像素总数。"""
    if predictions.shape != targets.shape:
        raise ValueError('预测与标注形状不一致')
    squared = map_binary(lambda p, t: (p - t) * (p - t), predictions, targets)
    total = sum_axis(squared).values()[0]
    count = 1
    for dim in squared.shape:
        count *= dim
    return total / count


def mse_grad(predictions, targets):
    """dY = 2 (P - T) / N_pixels。"""
    if predictions.shape != targets.shape:
        raise ValueError('预测与标注形状不一致')
    count = 1
    for dim in predictions.shape:
        count *= dim
    scale = 2.0 / count
    return map_binary(lambda p, t: scale * (p - t), predictions, targets)
