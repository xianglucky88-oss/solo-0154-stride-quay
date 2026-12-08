from .layout import Layout


def diagonal(view, offset=0):
    if len(view.shape) != 2 or type(offset) is not int:
        raise ValueError('a matrix and integer diagonal offset are required')
    rows, cols = view.shape
    start_row, start_col = max(0, -offset), max(0, offset)
    length = max(0, min(rows - start_row, cols - start_col))
    row_step, col_step = view.layout.strides
    start = view.layout.offset + start_row * row_step + start_col * col_step
    return view.with_layout(Layout((length,), (row_step + col_step,), start))
