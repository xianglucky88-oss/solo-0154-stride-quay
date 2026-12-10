"""Read-only sample sources with original-coordinate routing.

Two backends implement the same tiny interface:

* :class:`WholeRecordSource` reads complete in-process records (the public
  whole-segment validation reference);
* :class:`FragmentSource` keeps uploaded fragments at their endpoints and
  resolves every original position through fragment coverage plus Stride Quay
  logical views.  It never concatenates fragments and never materializes a
  whole record or fragment; the only data reads are single positions reached
  via ``Tensor.at``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from ..view import Tensor
from .spec import Fragment, RecordSpec


class SampleSource(Protocol):
    """Read-only access to the two channels of every record."""

    def record_length(self, record_id: str) -> int: ...

    def has(self, record_id: str, channel: int, position: int) -> bool:
        """Whether ``position`` of ``channel`` exists in the original record."""
        ...

    def read(self, record_id: str, channel: int, position: int) -> float:
        """Read one original sample through its logical tensor coordinate."""
        ...


@dataclass
class ReadAuditor:
    """Counts and optionally records every single-position data read.

    The coherence kernel reads exactly the samples of accepted windows (each
    valid window reads ``2 * window_length`` positions).  The auditor makes
    the "no bulk copy / no reconstruction" constraint observable.
    """

    total_reads: int = 0
    per_fragment: dict[str, int] = field(default_factory=dict)
    events: list[tuple[str, int, float]] = field(default_factory=list)
    record_events: bool = True

    def record(self, fragment_id: str, local_index: int, value: float) -> None:
        self.total_reads += 1
        self.per_fragment[fragment_id] = self.per_fragment.get(fragment_id, 0) + 1
        if self.record_events:
            self.events.append((fragment_id, local_index, float(value)))


def _as_position_reader(values: Any) -> tuple[int, Any]:
    if isinstance(values, Tensor):
        if len(values.shape) != 1:
            raise ValueError("record channel tensors must be one-dimensional")
        return values.shape[0], values.at
    try:
        length = len(values)
    except TypeError as exc:
        raise ValueError("record channel data must be a sequence or a Tensor") from exc

    def read(position: int) -> float:
        return float(values[position])

    return length, read


class WholeRecordSource:
    """Whole-record backend used by the public validation reference."""

    def __init__(
        self,
        records: Sequence[RecordSpec],
        channel_data: dict[str, tuple[Any, Any]],
    ) -> None:
        self._lengths = {record.record_id: record.length for record in records}
        self._readers: dict[str, tuple[tuple[int, Any], tuple[int, Any]]] = {}
        for record in records:
            if record.record_id not in channel_data:
                raise ValueError(f"missing channel data for record {record.record_id!r}")
            channel0, channel1 = channel_data[record.record_id]
            reader0 = _as_position_reader(channel0)
            reader1 = _as_position_reader(channel1)
            if reader0[0] != record.length or reader1[0] != record.length:
                raise ValueError(
                    f"channel data length for record {record.record_id!r} does not match "
                    f"RecordSpec.length={record.length}"
                )
            self._readers[record.record_id] = (reader0, reader1)

    def record_length(self, record_id: str) -> int:
        return self._lengths[record_id]

    def has(self, record_id: str, channel: int, position: int) -> bool:
        length = self._lengths[record_id]
        return isinstance(position, int) and not isinstance(position, bool) and 0 <= position < length

    def read(self, record_id: str, channel: int, position: int) -> float:
        if channel not in (0, 1):
            raise ValueError("channel must be 0 or 1")
        length, reader = self._readers[record_id][channel]
        if not 0 <= position < length:
            raise IndexError(f"position {position} outside record {record_id!r}")
        return float(reader(position))


class FragmentSource:
    """Fragment-routed backend for the sharded training path."""

    def __init__(
        self,
        records: Sequence[RecordSpec],
        fragments: Sequence[Fragment],
        *,
        auditor: ReadAuditor | None = None,
    ) -> None:
        self._lengths = {record.record_id: record.length for record in records}
        self._record_ids = tuple(self._lengths)
        self.auditor = auditor
        self._groups: dict[tuple[str, int], list[Fragment]] = {}
        for fragment in fragments:
            if fragment.record_id not in self._lengths:
                raise ValueError(
                    f"fragment {fragment.fragment_id!r} references unknown record "
                    f"{fragment.record_id!r}"
                )
            if fragment.end > self._lengths[fragment.record_id]:
                raise ValueError(
                    f"fragment {fragment.fragment_id!r} covers positions beyond record "
                    f"{fragment.record_id!r} length {self._lengths[fragment.record_id]}"
                )
            key = (fragment.record_id, fragment.channel)
            self._groups.setdefault(key, []).append(fragment)
        for group in self._groups.values():
            group.sort(key=lambda frag: (frag.offset, frag.fragment_id))

    def record_length(self, record_id: str) -> int:
        return self._lengths[record_id]

    def fragments(self, record_id: str, channel: int) -> tuple[Fragment, ...]:
        return tuple(self._groups.get((record_id, channel), ()))

    def _locate(self, record_id: str, channel: int, position: int) -> Fragment | None:
        for fragment in self._groups.get((record_id, channel), ()):
            if fragment.offset <= position < fragment.end:
                return fragment
        return None

    def has(self, record_id: str, channel: int, position: int) -> bool:
        if record_id not in self._lengths or channel not in (0, 1):
            return False
        if not isinstance(position, int) or isinstance(position, bool):
            return False
        if not 0 <= position < self._lengths[record_id]:
            return False
        return self._locate(record_id, channel, position) is not None

    def read(self, record_id: str, channel: int, position: int) -> float:
        fragment = self._locate(record_id, channel, position)
        if fragment is None:
            raise IndexError(
                f"no fragment at {record_id!r} channel {channel} position {position}"
            )
        local_index = position - fragment.offset
        value = float(fragment.view.at(local_index))
        if self.auditor is not None:
            self.auditor.record(fragment.fragment_id, local_index, value)
        return value
