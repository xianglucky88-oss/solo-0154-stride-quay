from .shape import size


def distinct_addresses(layout):
    """Exact injectivity check with a stride-separation fast path."""
    n = size(layout.shape)
    if n <= 1:
        return True
    span = 0
    for step, length in sorted((abs(s), d) for d, s in zip(layout.shape, layout.strides) if d > 1):
        if not step:
            return False
        if step <= span:
            return len(set(layout.addresses())) == n
        span += step * (length - 1)
    return True
