"""分块联邦下的转置卷积训练一步。

数据模型
========
- 输入端：低分辨率输入 X 按 ``input_tiling`` 切成片块，每片只存在所属端，
  其它端永远拿不到整图，只能按"光环请求"读取计算自己输出片块所必需的
  最小矩形。
- 标注端：高分辨率标注 Y* 按 ``target_tiling`` 切成片块；每个输出片块
  归属一个端，该端负责整图转置卷积在这片输出坐标上的全部预测。
- 两套分块相互独立，因此一个输出像素可以同时受多个输入片块影响。

一致性的来源
============
集中式前向里每个输出像素是一个 fsum；联邦端在本地把该像素依赖的、
可能来自不同输入片块的输入值通过光环交换凑齐，求和项与顺序无关的精确
加法（math.fsum）保证数值相同。反向同理：
- 卷积核梯度 dW 的每一项只依赖一个输出像素，按输出片块各算各的，再做
  一次全归约，天然不重不漏；
- 输入梯度 dX 的每一项按"影响来源"散加回输入像素，跨输入片块的贡献
  通过消息寄回该输入像素的所属端累加，同样不重不漏。
"""
from math import fsum

from stridequay import assign, select, tensor

from .tiling import Tiling


# --------------------------------------------------------------------------- #
# 整图 <-> 片块字典
# --------------------------------------------------------------------------- #
def split_tiles(full, tiling):
    """把 (N, C, H, W) 整图按分块切成 {(th, tw): 张量}，逻辑上分发到各端。"""
    if full.shape[2:] != (tiling.bounds_h[-1][1], tiling.bounds_w[-1][1]):
        raise ValueError('张量空间尺寸与分块不匹配')
    pieces = {}
    for th, tw in [(r, c) for r in range(tiling.shape[0])
                   for c in range(tiling.shape[1])]:
        (h0, h1), (w0, w1) = tiling.bounds(th, tw)
        pieces[(th, tw)] = select(full, slice(None), slice(None),
                                  slice(h0, h1), slice(w0, w1))
    return pieces


def assemble_tiles(pieces, tiling, n, channels):
    """把片块字典拼回 (N, C, H, W) 整图，用于测试时与集中式结果对照。"""
    height = tiling.bounds_h[-1][1]
    width = tiling.bounds_w[-1][1]
    full = tensor((n, channels, height, width),
                  [0.0] * (n * channels * height * width))
    for (th, tw), piece in pieces.items():
        (h0, h1), (w0, w1) = tiling.bounds(th, tw)
        if piece.shape != (n, channels, h1 - h0, w1 - w0):
            raise ValueError('片块形状与其分块区间不符')
        assign(select(full, slice(None), slice(None),
                      slice(h0, h1), slice(w0, w1)), piece)
    return full


# --------------------------------------------------------------------------- #
# 通信记录：任何跨端数据流动都在这里留痕，便于核查"输入不出端"
# --------------------------------------------------------------------------- #
class _MessageLog:
    def __init__(self):
        self.halo_requests = []   # 输出端 -> 输入端，只含最小包围矩形
        self.grad_mail = 0        # 回寄给输入端的 dX 贡献条数

    def record_halo(self, out_party, in_party, h0, h1, w0, w1):
        self.halo_requests.append(
            {'from': out_party, 'to': in_party,
             'box': (h0, h1, w0, w1)})

    def record_gradient_mail(self):
        self.grad_mail += 1


# --------------------------------------------------------------------------- #
# 联邦
# --------------------------------------------------------------------------- #
class Federation:
    """持有两套分块、各方私有片块和共享卷积核的联邦运行时（进程内模拟）。"""

    def __init__(self, inputs_full, targets_full, weights,
                 input_tiling, target_tiling, stride=1, padding=0):
        n, ci, hi, wi = inputs_full.shape
        n2, co, ho, wo = targets_full.shape
        if n != n2:
            raise ValueError('输入与标注的批大小不一致')
        self.n, self.ci, self.co = n, ci, co
        self.hi, self.wi, self.ho, self.wo = hi, wi, ho, wo
        self.kh, self.kw = weights.shape[2:]
        self.stride, self.padding = stride, padding
        self.weights = weights
        self.input_tiling = input_tiling
        self.target_tiling = target_tiling
        # 私有数据：外部只保留分块后的引用，整图不再被各端直接访问。
        self._input_parts = split_tiles(inputs_full, input_tiling)
        self._target_parts = split_tiles(targets_full, target_tiling)
        self.message_log = _MessageLog()

    # -- 输入端对外暴露的唯一能力：按最小矩形提供只读输入值 --------------- #
    def serve_input_box(self, h0, h1, w0, w1, requester):
        """输入片块所有端联合响应一个光环请求，返回带全局坐标的最小数据。

        返回 ((h0,h1),(w0,w1), values)，values 按 (N, Ci, h, w) 行优先；
        请求矩形之外的数据不会被读取。
        """
        h0 = max(0, h0)
        w0 = max(0, w0)
        h1 = min(self.hi, h1)
        w1 = min(self.wi, w1)
        values = []
        for b in range(self.n):
            for c in range(self.ci):
                for a in range(h0, h1):
                    for z in range(w0, w1):
                        owner = self.input_tiling.owner_of(a, z)
                        self.message_log.record_halo(
                            requester, owner, h0, h1, w0, w1)
                        local_a = a - self.input_tiling.bounds_h[owner[0]][0]
                        local_z = z - self.input_tiling.bounds_w[owner[1]][0]
                        values.append(self._input_parts[owner].at(
                            b, c, local_a, local_z))
        return (h0, h1), (w0, w1), values

    # -- 单个输出端：取光环、算自己那片预测与两路局部梯度 --------------- #
    def _run_output_party(self, ot):
        (th, tw) = ot
        (oh0, oh1), (ow0, ow1) = self.target_tiling.bounds(th, tw)
        s, p = self.stride, self.padding

        # 1) 计算这片输出依赖的输入包围矩形（越界部分由 serve 裁掉）。
        inh0 = s * oh0 - p
        inh1 = s * (oh1 - 1) - p + self.kh
        inw0 = s * ow0 - p
        inw1 = s * (ow1 - 1) - p + self.kw
        box, box_w, halo_values = self.serve_input_box(
            inh0, inh1, inw0, inw1, requester=ot)
        (bh0, bh1), (bw0, bw1) = box, box_w
        halo_h, halo_w = bh1 - bh0, bw1 - bw0

        def halo_value(b, c, a, z):
            return halo_values[((b * self.ci + c) * halo_h + (a - bh0))
                               * halo_w + (z - bw0)]

        # 2) 本地预测、MSE 上游梯度，并同时累计局部 dW、局部 dX 贡献。
        # 全部用 fsum 精确求和，且每个输出像素的求和项与集中式参考完全相同。
        pred_values, dy_values = [], []
        local_dw = {}          # (co,ci,u,v) -> 部分和
        dx_contrib = {}        # (n,ci,a,z) -> 部分和，稍后寄回输入所属端
        target_piece = self._target_parts[ot]
        for b in range(self.n):
            for o in range(self.co):
                for li, i in enumerate(range(oh0, oh1)):
                    for lj, j in enumerate(range(ow0, ow1)):
                        pred_terms = []
                        touched = []   # 本像素实际触达的 (c,u,v,a,z)
                        for c in range(self.ci):
                            for u in range(self.kh):
                                a = s * i - p + u
                                if not bh0 <= a < bh1:
                                    continue
                                for v in range(self.kw):
                                    z = s * j - p + v
                                    if not bw0 <= z < bw1:
                                        continue
                                    xval = halo_value(b, c, a, z)
                                    wval = self.weights.at(o, c, u, v)
                                    pred_terms.append(wval * xval)
                                    touched.append((c, u, v, a, z,
                                                    xval, wval))
                        acc = fsum(pred_terms)
                        pred_values.append(acc)
                        target = target_piece.at(b, o, li, lj)
                        dy = 2.0 * (acc - target)  # 先不带 1/像素数，归约时统一缩放
                        dy_values.append(dy)
                        if dy != 0.0:
                            for c, u, v, a, z, xval, wval in touched:
                                key_w = (o, c, u, v)
                                local_dw[key_w] = local_dw.get(key_w, 0.0) + dy * xval
                                key_x = (b, c, a, z)
                                dx_contrib[key_x] = dx_contrib.get(key_x, 0.0) + dy * wval

        tile_h, tile_w = oh1 - oh0, ow1 - ow0
        pred = tensor((self.n, self.co, tile_h, tile_w), pred_values)
        dy_tile = tensor((self.n, self.co, tile_h, tile_w), dy_values)

        # 3) 输入梯度贡献按输入像素所属端分箱后"邮寄"，由输入端累加。
        dx_mail = {}
        for (b, c, a, z), value in dx_contrib.items():
            owner = self.input_tiling.owner_of(a, z)
            dx_mail.setdefault(owner, []).append((b, c, a, z, value))
            self.message_log.record_gradient_mail()
        return pred, dy_tile, local_dw, dx_mail

    def train_step(self):
        """执行一轮联邦训练，返回预测片块、批 MSE、dW、各端输入梯度片块。"""
        output_tiles = [(r, c) for r in range(self.target_tiling.shape[0])
                        for c in range(self.target_tiling.shape[1])]
        pred_parts, dy_parts, dw_sum, dx_mailboxes = {}, {}, {}, {}
        squared_sum = 0.0
        pixel_count = self.n * self.co * self.ho * self.wo

        for ot in output_tiles:
            pred, dy_tile, local_dw, dx_mail = self._run_output_party(ot)
            pred_parts[ot] = pred
            dy_parts[ot] = dy_tile
            for key, value in local_dw.items():       # 共享核梯度：全归约
                dw_sum[key] = dw_sum.get(key, 0.0) + value
            for owner, items in dx_mail.items():      # 输入梯度：按原端收件
                dx_mailboxes.setdefault(owner, []).extend(items)
            target_piece = self._target_parts[ot]
            for pval, tval in zip(pred.values(), target_piece.values()):
                squared_sum += (pval - tval) ** 2

        # 统一的 MSE 缩放，保证与集中式 dY = 2(P-T)/N_pixels 完全一致。
        scale = 1.0 / pixel_count
        dw_values = [dw_sum.get((o, c, u, v), 0.0) * scale
                     for o in range(self.co) for c in range(self.ci)
                     for u in range(self.kh) for v in range(self.kw)]
        grad_weights = tensor((self.co, self.ci, self.kh, self.kw), dw_values)

        # 输入端在自己的私有片块上累加收件箱，得到原输入形状的分块梯度。
        grad_input_parts = {}
        for it, piece in self._input_parts.items():
            (h0, h1), (w0, w1) = self.input_tiling.bounds(*it)
            local = [[[[0.0 for _ in range(w1 - w0)] for _ in range(h1 - h0)]
                      for _ in range(self.ci)] for _ in range(self.n)]
            for b, c, a, z, value in dx_mailboxes.get(it, []):
                local[b][c][a - h0][z - w0] += value * scale
            values = [local[b][c][a][z] for b in range(self.n)
                      for c in range(self.ci) for a in range(h1 - h0)
                      for z in range(w1 - w0)]
            grad_input_parts[it] = tensor(
                (self.n, self.ci, h1 - h0, w1 - w0), values)

        loss = squared_sum / pixel_count
        return pred_parts, loss, grad_weights, grad_input_parts


def federated_train_step(inputs_full, targets_full, weights,
                         input_tiling, target_tiling, stride=1, padding=0):
    """便捷函数：构建联邦并跑一步，返回 (预测整图, 损失, dW, dX 整图)。

    整图仅在测试驱动侧用于组装对照；联邦内部各端只持有自己的片块。
    """
    fed = Federation(inputs_full, targets_full, weights,
                     input_tiling, target_tiling, stride, padding)
    pred_parts, loss, grad_weights, grad_input_parts = fed.train_step()
    predictions = assemble_tiles(pred_parts, fed.target_tiling,
                                 fed.n, fed.co)
    grad_inputs = assemble_tiles(grad_input_parts, fed.input_tiling,
                                 fed.n, fed.ci)
    return predictions, loss, grad_weights, grad_inputs, fed
