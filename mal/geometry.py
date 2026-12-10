"""Original-image geometry for tiled Maximin Affinity Learning.

The grid coordinates used everywhere in this package always refer to the
*original* image: rows ``0 .. H-1`` top to bottom and columns ``0 .. W-1``
left to right.  Tiling only decides which storage holds a pixel; it never
renumbers a pixel and it never changes an edge key.
"""

# Horizontal edges connect (r, c) with (r, c + 1); vertical edges connect
# (r, c) with (r + 1, c).  The endpoint with the smaller (row, column)
# coordinate is always stored first, so an undirected edge has one canonical
# representation and one canonical coordinate key.
HORIZONTAL = "H"
VERTICAL = "V"


def pixel_id(height, width, row, col):
    """Flat id of an original-image pixel in row-major order."""
    if not (0 <= row < height and 0 <= col < width):
        raise IndexError(f"pixel ({row}, {col}) outside {height}x{width} image")
    return row * width + col


def pixel_coord(height, width, pid):
    if not 0 <= pid < height * width:
        raise IndexError(f"pixel id {pid} outside {height}x{width} image")
    return pid // width, pid % width


def edge_key(row, col, kind):
    """Canonical coordinate key of a four-neighbour edge.

    Returns ``(row, col, kind)`` where ``(row, col)`` is the endpoint with the
    smaller original-image coordinate.  Tuple ordering therefore gives the
    deterministic edge ordering required by the acceptance criteria.
    """
    if kind == HORIZONTAL:
        return (row, col, 0)
    if kind == VERTICAL:
        return (row, col, 1)
    raise ValueError(f"unknown edge kind {kind!r}")


def edge_endpoints(height, width, key):
    """Return the two original-image pixel coordinates of an edge key."""
    row, col, kind = key
    if kind == 0:
        if not (0 <= row < height and 0 <= col < width - 1):
            raise IndexError(f"edge key {key} outside {height}x{width} image")
        return (row, col), (row, col + 1)
    if not (0 <= row < height - 1 and 0 <= col < width):
        raise IndexError(f"edge key {key} outside {height}x{width} image")
    return (row, col), (row + 1, col)


def all_edge_keys(height, width):
    """Canonical keys of every four-neighbour edge of the whole image.

    Enumeration is purely coordinate based.  It is independent of tiling,
    block submission order and tensor views, which is what makes a
    block-delivered graph identical to the whole-image graph.
    """
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    keys = []
    for row in range(height):
        for col in range(width - 1):
            keys.append(edge_key(row, col, HORIZONTAL))
    for row in range(height - 1):
        for col in range(width):
            keys.append(edge_key(row, col, VERTICAL))
    return keys


def is_seam(key, row_cuts, col_cuts):
    """Whether an edge crosses a tile seam.

    ``row_cuts`` / ``col_cuts`` are the sorted lists of split positions
    (a horizontal edge between columns ``c`` and ``c+1`` is a seam when
    ``c+1`` is a column cut, and symmetrically for vertical edges).
    """
    row, col, kind = key
    if kind == 0:
        return (col + 1) in col_cuts
    return (row + 1) in row_cuts
