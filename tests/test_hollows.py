"""Hollows (curve2flood.spreaders.fldpln.hollows): a depression takes no more water than its river brings."""
import json
import logging

import numpy as np
import pandas as pd
import polars as pl
import pytest
from osgeo import gdal, osr

from curve2flood import Curve2Flood_MainFunction
from curve2flood._log import LOG
from curve2flood.spreaders import fldpln
from curve2flood.spreaders.fldpln import hollows as H
from curve2flood.spreaders.fldpln import library_writer, mapping

NCOLS = 30
RIVER = 7
DAY = 86400.0
UTM = osr.SpatialReference()
UTM.ImportFromEPSG(32612)
UTM = UTM.ExportToWkt()
# The rows of the terrain below: a river's, and south of it two hollows, each behind its rim
FIRST, SECOND = slice(7, 15), slice(16, 22)


def _terrain():
    """``(dem, filled, flow directions)`` of 1 m cells: a river east along row 3, 10 m high, and south of it a hollow
    behind a rim at 11 m, its ground 8 m high and up, and beyond that another behind a rim at 12 m."""
    heights = np.array([14, 13, 11.5, 10, 10.5, 10.8, 11, 8, 8.4, 8.8, 9.2, 9.6, 10, 10.4, 10.8, 12, 9, 9.5, 10, 10.5,
                        11, 11.5, 13, 14])
    dem = np.repeat(heights[:, None], NCOLS, axis=1).astype(np.float32)
    filled = dem.copy()
    filled[FIRST] = 11.0
    filled[SECOND] = 12.0
    fdr = np.full(dem.shape, 128, np.uint8)  # north, to the river
    fdr[:3] = 8                              # south
    fdr[3] = 2                               # east, along it
    fdr[3, -1] = 0
    return dem, filled, fdr


def _write(path, array):
    kind = gdal.GDT_Byte if array.dtype == np.uint8 else gdal.GDT_Float32
    ds = gdal.GetDriverByName("GTiff").Create(str(path), array.shape[1], array.shape[0], 1, kind)
    ds.SetGeoTransform([500000.0, 1.0, 0.0, 4500000.0, 0.0, -1.0])
    ds.SetProjection(UTM)
    ds.GetRasterBand(1).WriteArray(array)
    ds = None
    return str(path)


def _build(tmp_path, monkeypatch, terrain=None, streams=None, least=20.0, name="library.parquet", **kwargs):
    """The terrain's library, its hollows of ``least`` m3 or more, and what maps it: ``(path, flow directions,
    streams)``."""
    monkeypatch.setattr(H, "MIN_HOLLOW_M3", least)
    dem, filled, fdr = _terrain() if terrain is None else terrain
    if streams is None:
        streams = pd.DataFrame({"start_pixel": [3 * NCOLS], "end_pixel": [4 * NCOLS - 1], "length": [NCOLS],
                                "stream_id": [RIVER]})
    streams.to_parquet(tmp_path / "streams.parquet")
    path = tmp_path / name
    fldpln.build_fldpln_library(_write(tmp_path / "dem.tif", dem), _write(tmp_path / "filled.tif", filled),
                                str(tmp_path / "streams.parquet"), _write(tmp_path / "fdr.tif", fdr), str(path),
                                pbar=False, **{"fldmx": 5.0, "fldmn": 0.1, "dh": 0.1, "parallel": False, **kwargs})
    return str(path), fdr, streams


def _map(library, depth, flow, days, dem=None):
    """The depth raster (0 where dry) with the river ``depth`` deep, at ``flow`` m3/s."""
    path, fdr, streams = library
    vdt = pl.DataFrame({"COMID": np.full(NCOLS, RIVER), "Row": np.full(NCOLS, 3), "Col": np.arange(NCOLS),
                        "Elev": np.full(NCOLS, 10.0), "WSE": np.full(NCOLS, 10.0 + depth)})
    source = pl.scan_csv(path) if path.endswith(".csv") else path
    out = fldpln.make_fldpln_flood_map(vdt, fdr, source, streams, fill_days=days, flows={RIVER: flow})
    return np.nan_to_num(out)


def test_a_hollow_floods_with_the_water_its_river_brings(tmp_path, monkeypatch):
    """Water over the rim fills the hollow behind it, unless the river can't bring as much: then it stands in the
    lowest ground, as much as the river brought, and the hollow beyond stays dry."""
    library = _build(tmp_path, monkeypatch)
    dem, filled, _ = _terrain()
    volume = float((filled - dem)[FIRST].sum())
    whole = _map(library, 3.0, 1e-9, 0)
    assert (whole[FIRST] > 0).all() and (whole[SECOND] > 0).all()
    assert np.allclose(whole[FIRST], 13.0 - dem[FIRST])  # to the river's level

    enough = 1.01 * volume / (3 * DAY)
    second = float((filled - dem)[SECOND].sum())
    assert second < volume
    assert np.array_equal(_map(library, 3.0, enough, 3), whole)

    part = _map(library, 3.0, 0.25 * enough, 3)
    held = part[FIRST].sum()
    assert 0.2 * volume < held <= 0.2525 * volume
    # Level, over the lowest ground, and dry above it
    wet = part[FIRST] > 0
    level = (dem[FIRST] + part[FIRST])[wet]
    assert np.ptp(level) < 1e-4 and (dem[FIRST][~wet] >= level.max() - 1e-4).all() and 0 < wet.sum() < wet.size
    assert not part[SECOND].any() and not part[15].any()
    # The river's own banks are as they were, up to the rim
    assert np.array_equal(part[:7], whole[:7])
    # Twice the days is twice the water
    assert held < _map(library, 3.0, 0.25 * enough, 6)[FIRST].sum() <= 0.505 * volume


def test_a_hollow_the_river_does_not_reach_is_dry_and_one_without_a_flow_takes_none(tmp_path, monkeypatch):
    library = _build(tmp_path, monkeypatch)
    assert not _map(library, 0.9, 1.0, 3)[FIRST].any()   # below the rim
    assert not _map(library, 3.0, 0.0, 3)[FIRST].any()
    assert not _map(library, 3.0, np.nan, 3)[FIRST].any()


def test_small_hollows_fill(tmp_path, monkeypatch):
    """Hollows below MIN_HOLLOW_M3 aren't kept, and fill as they always did."""
    library = _build(tmp_path, monkeypatch, least=1e5)
    assert H.library_hollows(library[0]).volume.size == 1
    assert np.array_equal(_map(library, 3.0, 1e-9, 3), _map(library, 3.0, 1e-9, 0))


@pytest.mark.parametrize("begins", [0, 4], ids=["above", "in"])
def test_a_river_through_a_hollow_keeps_its_water(tmp_path, monkeypatch, begins):
    """A river that runs through a hollow keeps its own cells' depth, and its banks above and below, however little it
    carries; the hollow's land has what it brought. The slopes above the hollow are dry when the river begins in it:
    its water would only reach them through it, full."""
    heights = np.array([20, 19, 18, 17, 12, 12, 12, 12, 15, 14, 13], float)
    filled = np.repeat(heights[:, None], 21, axis=1) + 0.5 * np.abs(np.arange(21) - 10)
    dem = filled.copy()
    filled[4:8] = np.maximum(filled[4:8], 15.0)
    fdr = np.where(np.arange(21) < 10, 2, np.where(np.arange(21) > 10, 32, 8)) * np.ones((11, 1))
    fdr[-1, 10] = 0
    streams = pd.DataFrame({"start_pixel": [begins * 21 + 10], "end_pixel": [10 * 21 + 10], "length": [11 - begins],
                            "stream_id": [RIVER]})
    path, fdr, streams = _build(tmp_path, monkeypatch, tuple(a.astype(t) for a, t in (
        (dem, np.float32), (filled, np.float32), (fdr, np.uint8))), streams, least=5.0, max_reach_length=None)
    rows = np.arange(begins, 11)
    vdt = pl.DataFrame({"COMID": np.full(rows.size, RIVER), "Row": rows, "Col": np.full(rows.size, 10),
                        "Elev": dem[rows, 10], "WSE": filled[rows, 10] + 1.2})
    whole, part = (np.nan_to_num(fldpln.make_fldpln_flood_map(vdt, fdr, path, streams, fill_days=days,
                                                              flows={RIVER: 1e-5})) for days in (0, 3))
    assert np.array_equal(part[:, 10], whole[:, 10]) and (part[begins:, 10] > 0).all()
    outside = np.r_[0:4, 8:11]
    assert np.array_equal(part[outside], whole[outside])
    land = (filled > dem) & (np.arange(21) != 10)
    assert 0 < part[land].sum() <= 3 * DAY * 1e-5 < whole[land].sum()
    slopes = (filled == dem) & (filled > 15) & np.isin(np.arange(11), np.arange(4, 8))[:, None]
    assert whole[slopes].any() and part[slopes].any() == (begins == 0)


def test_water_in_a_hollow_does_not_count(tmp_path, monkeypatch):
    """A lake in a hollow is full already: only the land's volume has to be filled."""
    dem, filled, _ = _terrain()
    water = np.zeros(dem.shape, np.uint8)
    water[7:9] = 1
    _build(tmp_path, monkeypatch, water_mask=water)
    kept = H.library_hollows(tmp_path / "library.parquet")
    assert kept.volume.tolist() == pytest.approx([0, (filled - dem)[9:15].sum(), (filled - dem)[SECOND].sum()])
    assert kept.below.tolist() == [0, 0, 1]
    lake = np.arange(7 * NCOLS, 9 * NCOLS)
    assert not np.isin(lake, kept.cells[kept.code % 4 == 1]).any()
    assert np.isin(lake, kept.cells[kept.code % 4 == 2]).all()


def test_the_footer_gives_the_hollows_back(tmp_path, monkeypatch):
    path, _, _ = _build(tmp_path, monkeypatch)
    kept = H.library_hollows(path)
    assert kept.segment.tolist() == [0, 0] and kept.river.tolist() == [RIVER] * 2 and kept.hollow.tolist() == [1, 2]
    assert kept.dtf.tolist() == [100, 200] and not kept.start.any()  # up to each rim
    footer = kept.footer()[H.HOLLOWS_KEY]
    footer.decode("ascii")  # polars opens no Parquet file whose metadata isn't text
    assert pl.scan_parquet(path).collect().height
    value = json.loads(footer)
    value["version"] = 99
    monkeypatch.setattr(H.pq, "ParquetFile", lambda path: type("File", (), {
        "metadata": type("Metadata", (), {"metadata": {H.HOLLOWS_KEY: json.dumps(value).encode()}})}))
    with pytest.raises(ValueError, match="layout version 99"):
        H.library_hollows(path)


@pytest.mark.parametrize("older", ["parquet", "csv"])
def test_a_library_without_its_hollows_maps_as_before_and_says_so(tmp_path, monkeypatch, caplog, older):
    """A library an older curve2flood built, or a CSV one, has no hollows: they fill, with a warning."""
    path, fdr, streams = _build(tmp_path, monkeypatch)
    if older == "csv":
        library = _build(tmp_path, monkeypatch, name="library.csv")
    else:
        rows = pl.read_parquet(path)
        cells, fill = library_writer.library_fill(path)
        with library_writer.LibraryWriter(tmp_path / "older.parquet", footer=lambda: library_writer.fill_footer(
                cells, fill / np.float32(100))) as writer:
            writer.write({name: rows[name].to_numpy().astype(np.float32 if name == "DTF" else np.int32)
                          for name in rows.columns})
        library = str(tmp_path / "older.parquet"), fdr, streams
        assert H.library_hollows(library[0]) is None
    whole = _map(library, 3.0, 1e-9, 0)
    with caplog.at_level(logging.INFO, logger=LOG.name):
        assert np.array_equal(_map(library, 3.0, 1e-9, 3), whole)
    assert whole[SECOND].all() and "doesn't keep its hollows" in caplog.text


def _random_terrain(rng, shape=(40, 50)):
    """A rough DEM with a river down each of three columns, filled, with the flow directions of the filling (each cell
    toward the one it was reached from): ``(dem, filled, flow directions, streams)``."""
    import heapq
    nrows, ncols = shape
    code = {(-1, 1): 1, (0, 1): 2, (1, 1): 4, (1, 0): 8, (1, -1): 16, (0, -1): 32, (-1, -1): 64, (-1, 0): 128}
    coarse = rng.uniform(0, 6, (nrows // 5 + 2, ncols // 5 + 2))
    r, c = np.arange(nrows) / 5, np.arange(ncols) / 5
    rows = np.array([np.interp(c, np.arange(coarse.shape[1]), row) for row in coarse])
    dem = np.array([np.interp(r, np.arange(coarse.shape[0]), column) for column in rows.T]).T
    dem = np.round(10 + dem + rng.uniform(0, 0.3, shape), 2)
    rivers = [8, 25, 41]
    for column in rivers:
        dem[:, column] = 11 - 0.02 * np.arange(nrows)
    filled, fdr = np.full(shape, np.inf), np.zeros(shape, np.uint8)
    queue = []
    for column in rivers:
        for row in range(nrows):
            filled[row, column] = dem[row, column]
            fdr[row, column] = 8 if row < nrows - 1 else 0
            heapq.heappush(queue, (filled[row, column], row, column))
    while queue:
        level, row, column = heapq.heappop(queue)
        for (dr, dc), _ in code.items():
            a, b = row + dr, column + dc
            if 0 <= a < nrows and 0 <= b < ncols and np.isinf(filled[a, b]):
                filled[a, b] = max(level, dem[a, b])
                fdr[a, b] = code[-dr, -dc]
                heapq.heappush(queue, (filled[a, b], a, b))
    streams = pd.DataFrame({"start_pixel": rivers, "end_pixel": [(nrows - 1) * ncols + c for c in rivers],
                            "length": nrows, "stream_id": [101, 102, 103]})
    return (dem.astype(np.float32), filled.astype(np.float32), fdr), streams


def _random_events(rng, segments, n):
    """``n`` events' depths by segment, each deeper than the last, and their flows, larger."""
    depth = np.sort(rng.uniform(0.2, 5.0, (n, segments)), axis=0).astype(np.float32)
    flow = np.sort(10 ** rng.uniform(-5, -1.5, (n, 3)), axis=0)
    return list(depth), [dict(zip([101, 102, 103], f.tolist())) for f in flow]


@pytest.mark.parametrize("seed", range(6))
def test_random_floods(tmp_path, monkeypatch, seed):
    """On rough ground: no hollow's land holds more than the largest river brings, a larger event floods all a smaller
    one does, water is never deeper than without the limit, and events mapped together, or as bits, are as alone."""
    rng = np.random.default_rng(seed)
    terrain, streams = _random_terrain(rng)
    dem, filled, _ = terrain
    path, fdr, _ = _build(tmp_path, monkeypatch, terrain, streams, least=4.0, max_reach_length=12.0)
    cells = dem.size
    sources = mapping.library_sources(path, cells)
    kept = H.library_hollows(path)
    assert kept.volume.size > 3
    dofs, flows = _random_events(rng, int(kept.segment.max()) + 1, 7)
    limit = fldpln.hollow_water(path, sources, 0.5)
    waters = [limit.event(dof, flow) for dof, flow in zip(dofs, flows)]
    assert sum(water is not None for water in waters) >= 2
    together, alone, whole = [mapping.FloodDepths(path, sources, dem.shape) for _ in range(3)]
    for dof, water in zip(dofs, waters):
        together.add(dof, 0.0, water)
        whole.add(dof)
    before = np.zeros(cells)
    maps = []
    for e, (dof, water, flow) in enumerate(zip(dofs, waters, flows)):
        depth = together.take(e)
        assert np.array_equal(depth, alone.take(alone.add(dof, 0.0, water)), equal_nan=True)
        maps.append(depth)
        depth = np.nan_to_num(depth).ravel()
        most = np.nan_to_num(whole.take(e)).ravel()
        assert (depth <= most + 1e-5).all()
        assert water is not None or np.array_equal(depth, most)
        assert (depth >= before - 1e-5).all()
        before = depth
        for hollow, drop in ({} if water is None else water.drop).items():
            land = limit.land_in(hollow)
            held = depth[land].sum()
            assert held <= max(flow.values()) * 0.5 * DAY + 1e-3 and held < kept.volume[hollow]
            assert drop > 0 and (np.isfinite(drop) or held == 0)

    bits, deepest = mapping.simulation_flood_bits(path, sources, dofs, dem.shape, 0.0, True, waters)
    for e, depth in enumerate(maps):
        assert np.array_equal((bits[:, :, 0] >> np.uint64(e)) & np.uint64(1), depth > 0)
    assert np.array_equal(deepest, np.fmax.reduce(maps), equal_nan=True)


def _run(tmp_path, library, flow, **inputs):
    """The flood and depth rasters of a whole run (``Curve2Flood_MainFunction``) with the river at ``flow``."""
    pd.DataFrame({"COMID": RIVER, "Row": 3, "Col": range(NCOLS), "Elev": 10.0, "QBaseflow": 0.0, "Slope": 0.01,
                  "q_1": 1e-5, "q_2": 1.0, "t_1": 5.0, "t_2": 5.0, "wse_1": 13.0, "wse_2": 13.2, "v_1": 1.0,
                  "v_2": 1.0}).to_parquet(tmp_path / "vdt.parquet")
    pd.DataFrame({"COMID": [RIVER], "q": [flow]}).to_parquet(tmp_path / "flows.parquet")
    out = {key: str(tmp_path / f"{key}.tif") for key in ("OutFLD", "OutDEP")}
    Curve2Flood_MainFunction(args={
        "mapper": "Curve2Flood-FLDPLNpy", "Print_VDT_Database": tmp_path / "vdt.parquet",
        "COMID_Flow_File": tmp_path / "flows.parquet", "Flow_Direction_File": tmp_path / "fdr.tif",
        "Stream_Info_File": tmp_path / "streams.parquet", "FLDPLN_Library": library[0], "Make_Output_GPKG": False,
        **out, **inputs}, quiet=True)
    return [gdal.Open(path).ReadAsArray() for path in out.values()]


def test_a_run_limits_its_hollows_by_its_flows(tmp_path, monkeypatch):
    """Ten days by default, 0 for no limit, and each simulation of a stochastic run by its own flows."""
    library = _build(tmp_path, monkeypatch)
    flow = 3e-4
    flood, depth = _run(tmp_path, library, flow)
    depth = np.maximum(depth, 0)
    held = depth[FIRST].sum()
    assert 0.9 * 10 * DAY * flow < held <= 10 * DAY * flow and flood[FIRST].any() and not flood[SECOND].any()
    assert np.maximum(_run(tmp_path, library, flow, FLDPLN_Fill_Days=1)[1], 0)[FIRST].sum() <= DAY * flow
    for inputs in ({"flow": flow, "FLDPLN_Fill_Days": 0}, {"flow": 0.9}):
        flood, _ = _run(tmp_path, library, **inputs)
        assert flood[FIRST].all() and flood[SECOND].all()

    stochastic = {"Model_Type": "Stochastic", "Stochastic_Simulations": 70, "Stochastic_Flow_Sigma": 1.5}
    percent, _ = _run(tmp_path, library, 6e-4, **stochastic)
    # Lower ground floods in more simulations, and some fill the first hollow, or both
    rows = percent[FIRST][:, 0].astype(int)
    assert (np.diff(rows) <= 0).all() and rows[0] == 100 and 0 < percent[SECOND][0, 0] <= rows[-1] < 100


def test_how_far_below_its_rim_the_water_stands():
    fill = np.array([300, 200, 100, 0])
    assert H._drop(fill, 6.0) == 0.0
    assert H._drop(fill, 3.0) == 1.0  # 2 m and 1 m
    assert H._drop(fill, 0.5) == 2.5
    assert H._drop(fill, 0.0) == 3.0
    assert H._drop(fill, 5.999) == 0.01
