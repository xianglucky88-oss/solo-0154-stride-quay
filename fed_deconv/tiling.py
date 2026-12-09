"""分块描述：把高/宽两维按区间切成矩形片块网格。

输入片块和输出（标注）片块可以使用各自独立的 ``Tiling``，这正是"改变分块
方式"的含义。分块只切空间维，批维与通道维保持完整地留在所属端。
"""


class Tiling:
    """由每个空间轴的切分点描述的矩形分块。

    ``splits_h`` / ``splits_w`` 是各片块的起点坐标，例如 (0, 4, 7)
    表示沿该轴有 [0,4)、[4,7) 两个片块。
    """

    __slots__ = ('splits_h', 'splits_w', 'bounds_h', 'bounds_w')

    def __init__(self, height, width, splits_h, splits_w):
        self.splits_h = tuple(splits_h)
        self.splits_w = tuple(splits_w)
        if self.splits_h[0] != 0 or self.splits_h[-1] != height:
            raise ValueError('高度切分必须从 0 覆盖到整高')
        if self.splits_w[0] != 0 or self.splits_w[-1] != width:
            raise ValueError('宽度切分必须从 0 覆盖到整宽')
        if any(b <= a for a, b in zip(self.splits_h, self.splits_h[1:])) \
                or any(b <= a for a, b in zip(self.splits_w, self.splits_w[1:])):
            raise ValueError('切分点必须严格递增')
        self.bounds_h = tuple(zip(self.splits_h[:-1], self.splits_h[1:]))
        self.bounds_w = tuple(zip(self.splits_w[:-1], self.splits_w[1:]))

    @property
    def shape(self):
        return (len(self.bounds_h), len(self.bounds_w))

    @property
    def num_tiles(self):
        return len(self.bounds_h) * len(self.bounds_w)

    def bounds(self, th, tw):
        """返回片块 (th, tw) 在整图中的半开区间 (h0,h1),(w0,w1)。"""
        return self.bounds_h[th], self.bounds_w[tw]

    def owner_of(self, h, w):
        """整图像素 (h, w) 归属的片块坐标。"""
        th = self._axis_owner(self.bounds_h, h)
        tw = self._axis_owner(self.bounds_w, w)
        return th, tw

    @staticmethod
    def _axis_owner(bounds, coord):
        for index, (lo, hi) in enumerate(bounds):
            if lo <= coord < hi:
                return index
        raise IndexError('坐标超出分块覆盖范围')

    def tiles_touching(self, h0, h1, w0, w1):
        """与给定闭包矩形 [h0,h1)×[w0,w1) 有交集的全部片块坐标。"""
        rows = [th for th, (lo, hi) in enumerate(self.bounds_h)
                if hi > h0 and lo < h1]
        cols = [tw for tw, (lo, hi) in enumerate(self.bounds_w)
                if hi > w0 and lo < w1]
        return [(th, tw) for th in rows for tw in cols]

    @classmethod
    def uniform(cls, height, width, tile_h, tile_w):
        """等分（末尾片块可以更短）。"""
        sh = tuple(range(0, height, tile_h)) + (height,)
        sw = tuple(range(0, width, tile_w)) + (width,)
        return cls(height, width, sh, sw)

    @classmethod
    def single(cls, height, width):
        """整图一个片块，对应集中式场景。"""
        return cls(height, width, (0, height), (0, width))
