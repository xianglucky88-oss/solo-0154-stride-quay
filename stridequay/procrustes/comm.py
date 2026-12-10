"""In-process simulation of the collective communication between workers.

The real deployment would map :meth:`Communicator.all_reduce` onto a sum
all-reduce. The simulation keeps every local payload in the worker's own slot so
that "vectors stay on their owning end" is visible in the code: only the
summaries a worker explicitly passes to a collective ever leave it.

The mesh is driven by one OS thread per worker, so the collective is a barrier:
every worker deposits exactly once and every worker receives the same global
sum before the call returns. Rounds carry arrival and departure counters so
that workers leaving one barrier cannot confuse the next collective's deposits.
"""
import threading

from .linear import zeros


class NonUniqueAlignment(RuntimeError):
    """Raised when a leave-one-out Procrustes fit does not pin down one Q."""


class Communicator:
    """Synchronous mesh of ``world_size`` workers living in one process."""

    def __init__(self, world_size):
        if world_size < 1:
            raise ValueError('world size must be positive')
        self.world_size = world_size
        self._condition = threading.Condition()
        self._round = 0
        self._deposits = [None] * world_size
        self._arrivals = 0
        self._departures = 0
        self._result = None
        self.exchanged_items = 0
        self.collective_count = 0

    def all_reduce(self, rank, payload):
        """Sum-reduce one scalar or one matrix across the mesh."""
        with self._condition:
            round_number = self._round
            if self._deposits[rank] is not None:
                raise RuntimeError('each worker must contribute once per '
                                   'all-reduce')
            self._deposits[rank] = payload
            self._arrivals += 1
            if self._arrivals == self.world_size:
                self._result = self._reduce(self._deposits)
                self._condition.notify_all()
            else:
                self._condition.wait_for(
                    lambda: self._arrivals == self.world_size)
            result = self._result
            self._departures += 1
            if self._departures == self.world_size:
                # Last worker out arms the next round before anyone proceeds.
                self._deposits = [None] * self.world_size
                self._arrivals = 0
                self._departures = 0
                self._result = None
                self._round += 1
                self._condition.notify_all()
            else:
                self._condition.wait_for(
                    lambda: self._round != round_number)
            return result

    def _reduce(self, deposits):
        first = deposits[0]
        if isinstance(first, (int, float)):
            self.exchanged_items += 1
            self.collective_count += 1
            return sum(deposits)
        rows, cols = len(first), len(first[0])
        for matrix in deposits:
            if len(matrix) != rows or any(len(row) != cols for row in matrix):
                raise ValueError('all-reduce matrices must share shape')
        result = zeros(rows, cols)
        for matrix in deposits:
            for i in range(rows):
                for j in range(cols):
                    result[i][j] += matrix[i][j]
        self.exchanged_items += rows * cols
        self.collective_count += 1
        return result

    def reset_counters(self):
        with self._condition:
            self.exchanged_items = 0
            self.collective_count = 0
