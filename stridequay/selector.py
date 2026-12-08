def expand_selectors(selectors, rank):
    count = sum(item is not Ellipsis and item is not None for item in selectors)
    if count > rank or sum(item is Ellipsis for item in selectors) > 1:
        raise IndexError('invalid selector rank')
    full_axes = (slice(None),) * (rank - count)
    if not any(item is Ellipsis for item in selectors):
        return (*selectors, *full_axes)
    result = []
    for item in selectors:
        if item is Ellipsis:
            result.extend(full_axes)
        else:
            result.append(item)
    return tuple(result)
