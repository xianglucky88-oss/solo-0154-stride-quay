class Storage:
    """Fixed-size float storage. A view can never invalidate its address space."""

    __slots__ = ('_cells',)

    def __init__(self, values):
        self._cells = [float(value) for value in values]

    def __len__(self):
        return len(self._cells)

    def read(self, address):
        if not 0 <= address < len(self):
            raise IndexError('storage address out of range')
        return self._cells[address]

    def write(self, address, value):
        if not 0 <= address < len(self):
            raise IndexError('storage address out of range')
        self._cells[address] = float(value)
