from .aliasing import overlap
from .injectivity import distinct_addresses
from .shape import size


def describe(view, other=None):
    return {'shape': view.shape, 'strides': view.layout.strides, 'extent': view.layout.extent,
            'elements': size(view.shape), 'storage_cells': len(view.storage),
            'contiguous': view.layout.is_contiguous, 'injective': distinct_addresses(view.layout),
            'writable': view.writable and distinct_addresses(view.layout),
            'overlaps': overlap(view, other) if other is not None else None}
