from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from osgeo import gdal

from curve2flood._log import LOG
from curve2flood._raster import (
    _STRIP_ROWS,
    _read_rows,
    open_raster,
    write_overlay,
    write_threads,
)
from curve2flood.config import Config


def create_bathymetry(config: Config, E: np.ndarray | None, nrows: int, ncols: int, dem_geotransform: tuple,
                      dem_projection: str, bathymetry_creation_options: list[str] | None = None):
    """Write the topobathymetric DEM (``FSOutBATHY``): the DEM with ARC's
    bathymetry (``BATHY_Out_File``) burned in (see ``Create_Topobathy_Dataset``).
    ``E`` is the DEM padded by one cell, or None to read it from ``DEM_File``.
    Each cell is burned on its own, so the rasters are read, burned and
    written a strip of rows at a time.

    An ``FSOutBATHY`` ending in .vrt holds no copy of the DEM: it reads as
    ARC's bathymetry laid over ``DEM_File`` (see ``_lay_over_dem``).
    """
    LOG.info('Working on Bathymetry')
    bathy_ds: gdal.Dataset = open_raster(config.bathy_out_file)
    bathy_band: gdal.Band = bathy_ds.GetRasterBand(1)
    nodata = bathy_band.GetNoDataValue()
    if (bathy_ds.RasterYSize, bathy_ds.RasterXSize) != (nrows, ncols):
        raise ValueError(f"The bathymetry raster {config.bathy_out_file} is {bathy_ds.RasterYSize} by "
                         f"{bathy_ds.RasterXSize} cells, and the DEM {nrows} by {ncols}.")
    
    # The dataset is kept, or its band would outlive it
    dem_ds = None if E is not None else open_raster(config.dem_file)
    dem_band = None if dem_ds is None else dem_ds.GetRasterBand(1)

    def strips() -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Each strip's first row, the DEM, and ARC's bathymetry as it is in its file."""
        for r0 in range(0, nrows, _STRIP_ROWS):
            n = min(_STRIP_ROWS, nrows - r0)
            bathy = _read_rows(bathy_band, r0, n, ncols)
            yield r0, E[1 + r0:1 + r0 + n, 1:-1] if E is not None else _read_rows(dem_band, r0, n, ncols), bathy

    def burn(dem: np.ndarray, bathy: np.ndarray) -> np.ndarray:
        if nodata is not None:
            bathy = np.where(bathy == nodata, np.float32(np.nan), bathy)
        return Create_Topobathy_Dataset(dem, bathy, config.bathy_use_banks)

    creation_options = bathymetry_creation_options
    if creation_options is None:
        creation_options = [f"COMPRESS={config.compression}", 'PREDICTOR=2', write_threads()]

    def create(path: str | Path, options: list[str]) -> gdal.Dataset:
        ds: gdal.Dataset = gdal.GetDriverByName("GTiff").Create(str(path), xsize=ncols, ysize=nrows, bands=1,
                                                                eType=gdal.GDT_Float32, options=options)
        ds.SetGeoTransform(dem_geotransform)
        ds.SetProjection(dem_projection)
        return ds

    if Path(config.fsoutbathy).suffix.lower() == ".vrt":
        _lay_over_dem(config, np.nan if nodata is None else nodata, strips, burn,
                      lambda path: create(path, [*creation_options, "TILED=YES", "SPARSE_OK=TRUE"]))
        return

    out_ds = create(config.fsoutbathy, creation_options)
    out_band = out_ds.GetRasterBand(1)
    for r0, dem, bathy in strips():
        out_band.WriteArray(burn(dem, bathy), 0, r0)
        # Out of GDAL's block cache, which would hold every block until the file is closed
        out_band.FlushCache()
    # Closing the dataset writes it to disk
    out_band = out_ds = dem_band = dem_ds = None


def _lay_over_dem(config: Config, nodata: float, strips: Callable[[], Iterator], burn: Callable,
                  create: Callable[[Path], gdal.Dataset]) -> None:
    """Write ``FSOutBATHY`` as a VRT that reads as the burned DEM: ARC's own raster (no data ``nodata``) laid over
    ``DEM_File``.

    Where that isn't the burned DEM at every cell, as where ARC's bed is above the DEM without ``Bathy_Use_Banks``,
    the cells that are burned are written beside the VRT, to <its name>_changes.tif, and that is laid over the DEM.
    """
    def as_laid(dem: np.ndarray, bathy: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(bathy) if np.isnan(nodata) else bathy == nodata, dem, bathy)

    vrt = Path(config.fsoutbathy)
    changes = vrt.with_name(f"{vrt.stem}_changes.tif")
    changes.unlink(missing_ok=True)
    if all(np.array_equal(as_laid(dem, bathy), burn(dem, bathy), equal_nan=True) for _, dem, bathy in strips()):
        write_overlay(vrt, config.dem_file, config.bathy_out_file, gdal.GDT_Float32, nodata)
        return

    ds = create(changes)
    band: gdal.Band = ds.GetRasterBand(1)
    band.SetNoDataValue(np.nan)
    for r0, dem, bathy in strips():
        burned = burn(dem, bathy)
        band.WriteArray(np.where(burned != dem, burned, np.float32(np.nan)), 0, r0)
        band.FlushCache()

    band = ds = None
    write_overlay(vrt, config.dem_file, changes, gdal.GDT_Float32, np.nan)


def Create_Topobathy_Dataset(E: np.ndarray, Bathy: np.ndarray, Bathy_Use_Banks: bool) -> np.ndarray:
    """The DEM ``E`` with ARC's bathymetry ``Bathy`` burned in: ARC's bed
    elevation wherever it has one (finite), and the DEM elsewhere.  Unless
    ``Bathy_Use_Banks`` is set, the result is never above the DEM.

    ARC has already decided where its channel goes and filled the small gaps
    between its cross sections, so its raster is taken as it is: each rating
    curve's cell keeps the bed its curve was worked out on (the VDT's
    ``Elev``), and the channel keeps the banks its cross sections were carved
    with.
    """
    burned = np.where(np.isfinite(Bathy), Bathy, E).astype(np.float32, copy=False)
    if not Bathy_Use_Banks:
        np.minimum(burned, E, out=burned)

    return burned
