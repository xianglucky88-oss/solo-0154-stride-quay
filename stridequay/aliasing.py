def overlap(left, right):
    if left.storage is not right.storage:
        return False
    a, b = left.layout.extent, right.layout.extent
    if a is None or b is None or a[1] < b[0] or b[1] < a[0]:
        return False
    used = set(left.layout.addresses())
    return any(address in used for address in right.layout.addresses())
