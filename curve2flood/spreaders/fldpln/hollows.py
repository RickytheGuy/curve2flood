"""Hollows: how much water a river can put in a depression beside it.

The library floods a depression of the DEM to its rim as soon as any water reaches it, however little: the DTFs are
measured on the filled DEM. For a pit beside a river that is right within the hour. A dry lake bed 5 m below its rim and
60 km2 across took the water of a creek that needs five months to fill it.

So the library also keeps the DEM's hollows of ``MIN_HOLLOW_M3`` or more, and a flood map gives each no more water than
``FLDPLN_Fill_Days`` of the flow of the largest river whose water reaches it. In one that takes more to fill, the water
lies in its lowest ground. It doesn't reach its rim, so what the library floods through it, on the slopes above it or in
another hollow beyond, stays dry. A river on its way down to it floods what it did.
"""
import base64
import json
import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from curve2flood.config import is_parquet

from .library_writer import _hundredths
from .solvers import _next_downstream

# The least volume (m3) of a hollow the library keeps. Over the CONUS,
# those as large are 99% of the area flooded in hollows that take their river longer.
MIN_HOLLOW_M3 = 100_000.0

# The key of a Parquet library's footer metadata that keeps its hollows (see Hollows.footer), and its layout's version
HOLLOWS_KEY = b"curve2flood:fldpln_hollows"
HOLLOWS_VERSION = 1

# What a cell is to its hollow (``Hollows.code``): above it, its water running down into it, or in it, land or a river's
# or lake's water
_ABOVE, _LAND, _WATER = 0, 1, 2

# Where a segment begins to a hollow (``Hollows.start``): elsewhere, in it, or above it, running down into it
_ELSEWHERE, _IN, _UPSTREAM = 0, 1, 2

# Whether a hollow in a flood event is full, holds some water, or isn't reached but through one that isn't full
_FULL, _PART_FULL, _NOT_REACHED = 0, 1, 2


@dataclass
class Hollows:
    """The hollows of a library, numbered from 1, each after the one it drains into.

    ``volume`` (m3, up to the rim, over land) and ``below``, the hollow each
    drains into first, or 0, are by hollow; 0 is none.  ``cells`` (flat
    pixel ids, ascending) are the library's cells in a hollow or draining into
    one, and ``code`` four times that hollow, plus what the cell is to it
    (``_ABOVE``, ``_LAND`` or ``_WATER``).

    The rest are by row, one for each hollow a segment's water reaches, by
    segment and then hollow: ``segment``, the ``river`` (reach id) it is a
    piece of, the ``hollow``, its least ``dtf`` (hundredths of a metre), and
    where the segment ``start``s to it (``_ELSEWHERE``, ``_IN`` or
    ``_UPSTREAM``).
    """
    cell_m2: float
    volume: np.ndarray
    below: np.ndarray
    cells: np.ndarray
    code: np.ndarray
    segment: np.ndarray
    river: np.ndarray
    hollow: np.ndarray
    dtf: np.ndarray
    start: np.ndarray

    def footer(self) -> dict[bytes, bytes]:
        """The hollows as a Parquet library's footer metadata: JSON, its arrays base64 of their zstd-compressed bytes,
        as the library's fill (``fill_footer``)."""
        arrays = {"volume": self.volume.astype("<f8"), "below": self.below.astype("<i4"),
                  "gaps": np.diff(self.cells, prepend=0).astype("<i4"), "code": self.code.astype("<i4"),
                  "segment": self.segment.astype("<i4"), "river": self.river.astype("<i8"),
                  "hollow": self.hollow.astype("<i4"), "dtf": self.dtf.astype("<i4"),
                  "start": self.start.astype("u1")}
        codec = pa.Codec("zstd", compression_level=3)
        packed = {name: [values.dtype.str, int(values.size),
                         base64.b64encode(codec.compress(values.tobytes(), asbytes=True)).decode("ascii")]
                  for name, values in arrays.items()}
        value = {"version": HOLLOWS_VERSION, "cell_m2": self.cell_m2, "arrays": packed}
        return {HOLLOWS_KEY: json.dumps(value).encode()}


def library_hollows(path: str | os.PathLike) -> Hollows | None:
    """The hollows a Parquet library keeps (``Hollows.footer``). None for a library without them, as a CSV library or
    one an older curve2flood built."""
    if not is_parquet(path):
        return None

    value = (pq.ParquetFile(path).metadata.metadata or {}).get(HOLLOWS_KEY)
    if value is None:
        return None

    value = json.loads(value)
    if value["version"] != HOLLOWS_VERSION:
        raise ValueError(f"{path} keeps its hollows in layout version {value['version']}; this curve2flood reads "
                         f"version {HOLLOWS_VERSION}.")

    arrays = {}
    for name, (dtype, size, data) in value["arrays"].items():
        dtype = np.dtype(dtype)
        arrays[name] = np.frombuffer(pa.Codec("zstd").decompress(
            base64.b64decode(data), decompressed_size=size * dtype.itemsize, asbytes=True), dtype)
    cells = np.cumsum(arrays.pop("gaps"), dtype=np.int64)
    return Hollows(cell_m2=value["cell_m2"], cells=cells, **arrays)


class HollowFinder:
    """Finds a library's hollows as it is built: those of its filled DEM first, and then, from each segment's rows
    (``add``), the water that reaches them."""

    def __init__(self, filled_dem: np.ndarray, fill: np.ndarray, flow_direction: np.ndarray,
                 streams: np.ndarray, water: np.ndarray | None, segments: np.ndarray, rivers: np.ndarray,
                 cell_m2: float, highest: float):
        """``fill`` is the filled DEM above the DEM (flat; NaN where either has no data), ``streams`` the stream
        cells (flat), ``water`` where the rivers' water is besides, ``segments`` the library's segment table, ``rivers``
        each segment's reach, and ``highest`` how far above a hollow its water can back up (m)."""
        filled, fdr = filled_dem.ravel(), flow_direction.ravel()
        water = streams if water is None else streams | water.ravel()
        ncols = filled_dem.shape[1]
        self.cell_m2 = cell_m2
        inside, volume, level = _hollows(filled, fill, water, ncols, MIN_HOLLOW_M3 / cell_m2)
        # Numbered from the lowest up: a hollow comes after the one it drains into
        order = np.argsort(level, kind="stable")
        number = np.zeros(order.size + 1, np.int32)
        number[order + 1] = np.arange(1, order.size + 1)
        inside = number[inside]
        self.volume = np.r_[0.0, volume[order]] * cell_m2
        level = np.r_[0.0, level[order]]
        into, self.below = _drains_into(inside, level, fdr, ncols)
        # The hollow a segment's first pixel is in, and the first it drains into
        start = segments[:, 0]
        self._first = dict(zip(segments[:, 3].tolist(), zip(inside[start].tolist(), into[start].tolist())))
        # No water backs up from a hollow to the cells ``highest`` or more above it
        into[filled >= level[into] + highest] = 0
        # In uint16 when it fits: the raster is kept for the whole build
        self._code = np.empty(inside.size, np.uint16 if 4 * self.volume.size < 2 ** 16 else np.int32)
        _codes(self._code, inside, into, water)
        self._river = dict(zip(segments[:, 3].tolist(), np.asarray(rivers).tolist()))
        self._rows = []

    def add(self, segment: int, fpp: np.ndarray, dtf: np.ndarray) -> None:
        """Take in a segment's rows: how deep its water must be to reach each hollow."""
        if self.volume.size == 1:
            return

        least = _least_dtf(self._code, fpp, dtf, self.volume.size)
        hollow = np.flatnonzero(np.isfinite(least))
        start = np.full(self.volume.size, _ELSEWHERE, np.uint8)
        inside, h = self._first[segment]
        if inside:
            start[inside] = _IN
            h = self.below[inside]
        while h:
            start[h] = _UPSTREAM
            h = self.below[h]
        self._rows.append((np.full(hollow.size, segment), np.full(hollow.size, self._river[segment]), hollow,
                           _hundredths(least[hollow], np.inf)[0], start[hollow]))

    def hollows(self, in_library: np.ndarray) -> Hollows:
        """The hollows, once every segment's rows are in, with only the cells marked ``in_library`` (flat)."""
        self._rows.sort(key=lambda rows: rows[0][0] if rows[0].size else -1)
        kinds = (np.int32, np.int64, np.int32, np.int32, np.uint8)
        rows = [np.concatenate([np.empty(0, kind), *(part[i] for part in self._rows)]).astype(kind)
                for i, kind in enumerate(kinds)]
        cells = np.flatnonzero((self._code > 0) & in_library)
        return Hollows(self.cell_m2, self.volume, self.below, cells, self._code[cells].astype(np.int32), *rows)


@njit(cache=True)
def _hollows(filled: np.ndarray, fill: np.ndarray, water: np.ndarray, ncols: int, least: float
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hollows of a filled DEM: cells filled to one level, each beside another (8-connected), that hold ``least``
    or more over land (cells times metres).  Returns the hollow each cell is in, from 1, or 0, and each one's volume
    (cells times metres) and level."""
    nrows = filled.size // ncols
    inside = np.zeros(filled.size, np.int32)
    queue = np.empty(1024, np.int32)
    volumes, levels = [0.0], [0.0]  # numba's lists need a type
    for start in range(filled.size):
        if inside[start] != 0 or not fill[start] > 0:
            continue

        level, volume = filled[start], 0.0
        number = len(volumes)
        inside[start] = number
        queue[0] = start
        head, tail = 0, 1
        while head < tail:
            cell = queue[head]
            head += 1
            if not water[cell]:
                volume += fill[cell]
            row, col = cell // ncols, cell % ncols
            for r in range(max(row - 1, 0), min(row + 2, nrows)):
                for c in range(max(col - 1, 0), min(col + 2, ncols)):
                    beside = r * ncols + c
                    if inside[beside] == 0 and fill[beside] > 0 and filled[beside] == level:
                        inside[beside] = number
                        if tail == queue.size:
                            queue = _longer(queue)
                        queue[tail] = beside
                        tail += 1

        if volume >= least:
            volumes.append(volume)
            levels.append(float(level))
        else:
            for i in range(tail):
                inside[queue[i]] = -1  # looked at

    for cell in range(inside.size):
        inside[cell] = max(inside[cell], 0)
    return inside, np.array(volumes)[1:], np.array(levels)[1:]


@njit(cache=True)
def _longer(values: np.ndarray) -> np.ndarray:
    """A copy of ``values`` with as much room again."""
    longer = np.empty(2 * values.size, values.dtype)
    longer[:values.size] = values
    return longer


@njit(cache=True)
def _drains_into(inside: np.ndarray, level: np.ndarray, fdr: np.ndarray, ncols: int) -> tuple[np.ndarray, np.ndarray]:
    """The hollow each cell off the hollows drains into first, or 0, and the hollow each hollow does, or 0."""
    nrows = inside.size // ncols
    into = np.full(inside.size, -1, np.int32)
    path = np.empty(1024, np.int32)
    for start in range(inside.size):
        # Down to a hollow, or a cell that has been walked from, whose hollow is known, and then back over the path
        n, cell = 0, start
        while cell >= 0 and inside[cell] == 0 and into[cell] == -1:
            into[cell] = 0  # so a loop ends
            if n == path.size:
                path = _longer(path)
            path[n] = cell
            n += 1
            cell = _next_downstream(cell, fdr, nrows, ncols)
        if n > 0 and cell >= 0:
            hollow = max(inside[cell], into[cell])
            for i in range(n):
                into[path[i]] = hollow

    below = np.zeros(level.size, np.int32)
    for cell in range(inside.size):
        hollow = inside[cell]
        if hollow > 0:
            into[cell] = 0
            out = _next_downstream(cell, fdr, nrows, ncols)
            if out >= 0 and inside[out] != hollow:
                # One as high isn't below: two flats at one level can each drain into the other
                next_hollow = max(inside[out], into[out])
                if level[next_hollow] < level[hollow] and next_hollow > below[hollow]:
                    below[hollow] = next_hollow

    return into, below


@njit(cache=True)
def _codes(code: np.ndarray, inside: np.ndarray, into: np.ndarray, water: np.ndarray):
    """``Hollows.code`` of every cell, into ``code``."""
    for cell in range(code.size):
        if inside[cell] > 0:
            code[cell] = 4 * inside[cell] + (_WATER if water[cell] else _LAND)
        else:
            code[cell] = 4 * into[cell] + _ABOVE


@njit(cache=True, nogil=True)
def _least_dtf(code: np.ndarray, fpp: np.ndarray, dtf: np.ndarray, hollows: int) -> np.ndarray:
    """The least DTF of a segment's rows (``fpp``, ``dtf``) to the land in each of the ``hollows``, inf without one."""
    least = np.full(hollows, np.inf, np.float32)
    for i in range(fpp.size):
        c = np.int64(code[fpp[i]])
        if c & 3 == _LAND and dtf[i] < least[c >> 2]:
            least[c >> 2] = dtf[i]
    return least


@dataclass
class EventWater:
    """A flood event's water in a library's hollows (``HollowWater.event``).

    ``limit`` is by the hollows' rows (``Hollows``) and what a cell is to its
    hollow (``_ABOVE``, ``_LAND``, ``_WATER``): water of the row's segment
    that takes more than that DTF to reach such a cell has come through a
    hollow that isn't full, and isn't there; inf where none has.  ``drop`` is
    how far below its rim (m) the water stands in each hollow that isn't full,
    inf in a dry one."""
    of: "HollowWater"
    limit: np.ndarray
    drop: dict[int, float]

    def settle(self, heads: np.ndarray):
        """Lower the event's heads (flat, over the filled DEM, -inf where dry) in the hollows that aren't full to where
        their water stands."""
        for hollow, drop in self.drop.items():
            land = self.of.land_in(hollow)
            heads[land[heads[land] > -np.inf]] = -drop


class HollowWater:
    """Keeps the water in a library's hollows to what the rivers bring in ``fill_days`` (see ``FloodDepths``)."""

    def __init__(self, hollows: Hollows, fill_cells: np.ndarray, fill_values: np.ndarray, fill_days: float):
        """``fill_cells`` and ``fill_values`` are the library's (``LibrarySources``)."""
        self.hollows, self.seconds = hollows, 86400.0 * fill_days
        n = hollows.volume.size
        self._dtf = (hollows.dtf / 100.0).astype(np.float32)  # as the mapper reads a library's
        self._rows = np.argsort(hollows.hollow, kind="stable")
        self._first_row = np.searchsorted(hollows.hollow[self._rows], np.arange(n + 1))
        self._row_below = _rows_below(hollows.segment, hollows.hollow, hollows.below)
        self._rivers, self._river = np.unique(hollows.river, return_inverse=True)
        # The land in each hollow, one hollow after another, and its fill in hundredths of a metre
        in_hollow = hollows.code % 4 == _LAND
        hollow = hollows.code[in_hollow] // 4
        order = np.argsort(hollow, kind="stable")
        self._land = hollows.cells[in_hollow][order]
        self._first_land = np.searchsorted(hollow[order], np.arange(n + 1))
        self._fill = np.zeros(self._land.size, np.int64)
        if fill_cells.size:
            at = np.minimum(np.searchsorted(fill_cells, self._land), fill_cells.size - 1)
            found = fill_cells[at] == self._land
            self._fill[found] = np.rint(100.0 * fill_values[at[found]].astype(np.float64))

    def land_in(self, hollow: int) -> np.ndarray:
        """The land in a hollow (flat pixel ids)."""
        return self._land[self._first_land[hollow]:self._first_land[hollow + 1]]

    def event(self, dof: np.ndarray | None, flows: dict) -> EventWater | None:
        """An event's water: ``dof`` is its segments' depths (``segment_depths``), and ``flows`` its rivers' flows
        (m3/s, by reach id).  None when it fills every hollow it reaches."""
        if dof is None or self._rows.size == 0:
            return None

        segment = self.hollows.segment
        depth = np.full(segment.size, np.nan, np.float32)
        known = segment < dof.size
        depth[known] = dof[segment[known]]
        flow = np.nan_to_num(np.array([flows.get(river, 0.0) for river in self._rivers.tolist()], np.float64))
        limit, state, water = _event_water(self._rows, self._first_row, self._row_below, self._dtf,
                                           self.hollows.start, depth - self._dtf > 0,
                                           flow[self._river] * self.seconds, self.hollows.volume)
        drop = {}
        for hollow in np.flatnonzero(state != _FULL).tolist():
            fill = self._fill[self._first_land[hollow]:self._first_land[hollow + 1]]
            holds = water[hollow] / self.hollows.cell_m2
            drop[hollow] = np.inf if state[hollow] == _NOT_REACHED else _drop(fill, holds)
        return EventWater(self, limit, drop) if drop else None

    def limits(self, events: list[EventWater | None], cells: int, segments: int) -> tuple[np.ndarray, ...]:
        """What the mapper needs of several events' water (see ``mapping._deepest_heads_through``): ``Hollows.code``
        as a flat raster of ``cells``, where each of ``segments`` segments' rows start, the rows' hollows, and their
        limits by event."""
        code = np.zeros(cells, np.int32)
        code[self.hollows.cells] = self.hollows.code
        limit = np.full((self._dtf.size, 3, len(events)), np.inf, np.float32)
        for e, event in enumerate(events):
            if event is not None:
                limit[:, :, e] = event.limit
        return code, np.searchsorted(self.hollows.segment, np.arange(segments + 1)), self.hollows.hollow, limit


@njit(cache=True)
def _rows_below(segment: np.ndarray, hollow: np.ndarray, below: np.ndarray) -> np.ndarray:
    """Each row's segment's row (``Hollows``) for the hollow its own drains into, or -1."""
    rows = np.full(segment.size, -1, np.int64)
    of = np.full(below.size, -1, np.int64)
    first = 0
    for i in range(segment.size):
        if segment[i] != segment[first]:
            of[hollow[first:i]] = -1
            first = i
        of[hollow[i]] = i
        if below[hollow[i]] > 0:
            rows[i] = of[below[hollow[i]]]
    return rows


@njit(cache=True)
def _event_water(rows: np.ndarray, first: np.ndarray, row_below: np.ndarray, dtf: np.ndarray, start: np.ndarray,
                 reaches: np.ndarray, brings: np.ndarray, volume: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which hollows an event fills.  ``rows[first[h]:first[h + 1]]`` are the rows of hollow ``h``, ``reaches`` whether
    each one's segment is deep enough to reach it, and ``brings`` the water its river can bring (m3).  Returns
    ``EventWater.limit``, each hollow's state, and the water in it (m3).

    The largest river whose water reaches a hollow fills it: those of one river in turn, and its tributaries, bring
    the same water.  Water that has come through a hollow below that isn't full doesn't count."""
    limit = np.full((dtf.size, 3), np.inf, np.float32)
    state = np.zeros(volume.size, np.int8)
    water = np.zeros(volume.size)
    for h in range(1, volume.size):  # the hollow below comes first
        any_deep, any_reaches = False, False
        for i in rows[first[h]:first[h + 1]]:
            if not reaches[i]:
                continue

            any_deep = True
            if row_below[i] >= 0 and dtf[i] > limit[row_below[i], _ABOVE]:
                # None of the segment's water is in it
                limit[i, _ABOVE] = dtf[i]
                limit[i, _LAND] = limit[i, _WATER] = -1.0
                continue

            any_reaches = True
            water[h] = max(water[h], brings[i])

        if any_reaches and water[h] >= volume[h] or not any_deep:
            continue

        state[h] = _PART_FULL if any_reaches else _NOT_REACHED
        for i in rows[first[h]:first[h + 1]]:
            # A river that runs down into it floods its own banks on the way, and keeps its depth in it
            if start[i] != _UPSTREAM:
                limit[i, _ABOVE] = dtf[i]
            if start[i] == _ELSEWHERE:
                limit[i, _WATER] = -1.0

    return limit, state, water


def _drop(fill: np.ndarray, holds: float) -> float:
    """How far below its rim (m, in centimetres) the water stands in a hollow whose cells are ``fill`` hundredths of a
    metre deep, when it holds no more than ``holds`` (cells times metres)."""
    deeper = np.cumsum(np.bincount(fill)[::-1])[::-1]  # how many cells are d cm deep or more, by d
    held = np.r_[np.cumsum(deeper[1:][::-1])[::-1], 0] / 100.0  # with the water d cm below the rim
    return int(np.argmax(held <= holds)) / 100.0
