from dataclasses import dataclass
from .layout import Layout
from .storage import Storage


@dataclass(frozen=True, slots=True)
class Tensor:
    storage: Storage
    layout: Layout
    writable: bool = True

    def __post_init__(self):
        extent = self.layout.extent
        if extent is not None and (extent[0] < 0 or extent[1] >= len(self.storage)):
            raise ValueError('layout points outside its storage')

    @property
    def shape(self):
        return self.layout.shape

    def at(self, *indices):
        return self.storage.read(self.layout.address(indices))

    def values(self):
        return tuple(self.storage.read(address) for address in self.layout.addresses())

    def with_layout(self, layout, *, writable=True):
        return Tensor(self.storage, layout, self.writable and writable)
