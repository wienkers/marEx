"""Incremental zarr writer for the tracker's whole-field ID accumulator.

The gridded merge/split loop (:func:`marEx.track.merge_split.split_and_merge_objects`)
produces its output one time chunk at a time, as *concrete numpy*, from a Python loop.
That fits neither verb of :class:`marEx.core.compute_mode.Materialiser`: ``pin`` takes
bounded intermediates and ``stage`` takes a finished lazy graph. Hence a third verb.

Why a plain region write is safe here
-------------------------------------
The store is **write-only for the duration of the loop** -- nothing the loop writes is
ever read back before :meth:`finalise`. Two properties of the loop establish this, and
both must be preserved by anyone editing it:

1. A chunk is fully finalised before it is handed over. The end-of-chunk consolidation
   mutates ``chunk_data[{timedim: -1}]`` (``merge_split.py:960``) *before* the append at
   ``:963``; the in-loop mutation at ``:745`` only ever touches the current chunk.
2. Cross-chunk continuity comes from memory, not from the field. At ``relative_t == 0``
   and ``== 1`` the loop reads ``t-1``/``t-2`` from ``updated_chunks[-1]``
   (``merge_split.py:705-724``), *not* from the accumulator. That is exactly why the
   flush writes ``updated_chunks[:-1]`` and retains ``[-1:]``.

So: only write chunks the loop has finished with. Do **not** "simplify" the flush to
write every chunk immediately -- the retained chunk is still needed as the next chunk's
``t-1``/``t-2`` source, and a zarr region write cannot be un-written.

Coordinates
-----------
:meth:`_initialise` writes coordinates once. Eager coordinates are written with the
schema and chunked coordinates are streamed separately. :meth:`write` drops coordinates
from each region because zarr rejects mismatched coordinate extents.
"""

from pathlib import Path
from typing import List, Tuple, Union

import dask.array as da
import xarray as xr

from ..core.compute_mode import (
    datetime_coordinate_dtypes,
    open_zarr_with_coordinate_dtypes,
    prepare_zarr_datetime_coords,
)
from ..core.encoding import write_zarr
from ..logging_config import get_logger

logger = get_logger(__name__)


class ObjectIDRegionWriter:
    """Write disjoint time regions of an ID field to zarr, then re-open lazily.

    Parameters
    ----------
    template : xarray.DataArray
        The field whose schema (shape, dtype, dims, coords, chunking) the store takes.
        Its *values* are never written; only regions passed to :meth:`write` are.
    path : str or pathlib.Path
        Destination zarr store. Overwritten if it exists.
    timedim : str
        Name of the dimension the regions index.
    """

    def __init__(self, template: xr.DataArray, path: Union[str, Path], timedim: str) -> None:
        """Initialise the writer against ``template``'s schema; nothing is written yet."""
        self.path = str(path)
        self.timedim = timedim
        self.name = template.name or "ID_field"
        self._template = template
        self._initialised = False
        self._n_written = 0
        self._n_time = template.sizes[timedim]
        self._regions: List[Tuple[int, int]] = []

    def _initialise(self) -> None:
        """Write schema and coordinates, but no field data."""
        template = self._template
        dummy = da.empty(template.shape, chunks=template.chunks or template.shape, dtype=template.dtype)
        ds = prepare_zarr_datetime_coords(template.copy(deep=False, data=dummy).to_dataset(name=self.name))
        lazy_coords = [name for name, coord in ds.coords.items() if coord.chunks is not None]
        schema = ds.drop_vars(lazy_coords)
        if lazy_coords:
            # Infer the field's coordinate references from the schema. The lazy
            # append replaces group attributes, including global coordinate references.
            schema[self.name].attrs.pop("coordinates", None)
            schema[self.name].encoding.pop("coordinates", None)

        # With compute=False, Zarr writes the eager coordinates but only creates the
        # schema for the dummy field. Every ID value is supplied by write().
        write_zarr(schema, self.path, mode="w", compute=False, consolidated=False)
        if lazy_coords:
            coords = ds.coords.to_dataset().drop_vars(set(ds.coords) - set(lazy_coords))
            for name in lazy_coords:
                coord = coords[name].variable
                # Zarr allows a shorter final chunk. Retile any irregular axes.
                widths = {
                    dim: max(sizes)
                    for dim, sizes in zip(coord.dims, coord.chunks)
                    if len(set(sizes[:-1])) > 1 or sizes[-1] > sizes[0]
                }
                if widths:
                    coords[name] = coord.chunk(widths)
            write_zarr(coords, self.path, mode="a", consolidated=False)
        self._initialised = True
        logger.debug(f"Initialised ID-field region store at {self.path}")

    def write(self, start: int, end: int, data: xr.DataArray) -> None:
        """Write one finished time region.

        Parameters
        ----------
        start, end : int
            Half-open region bounds along ``timedim``.
        data : xarray.DataArray
            The finished chunk. Length along ``timedim`` must equal ``end - start``.
        """
        if not self._initialised:
            self._initialise()

        if data.sizes[self.timedim] != end - start:
            raise ValueError(
                f"region [{start}, {end}) expects {end - start} steps along {self.timedim}, got {data.sizes[self.timedim]}"
            )

        ds = data.to_dataset(name=self.name)
        # Coordinates were written by _initialise; a region write must carry only the
        # data variable, or zarr rejects the mismatched coordinate extents.
        ds = ds.drop_vars(list(ds.coords))
        write_zarr(ds, self.path, region={self.timedim: slice(start, end)}, consolidated=False)
        self._n_written += 1
        self._regions.append((start, end))

    def finalise(self) -> xr.DataArray:
        """Re-open the completed store lazily.

        Checks that the written regions exactly tile ``[0, n_time)`` -- no gaps, no
        overlaps -- before returning. A dropped or duplicated region would otherwise leave
        zarr fill values (zeros) silently standing in for real data: data-shaped
        corruption rather than a crash, and invisible to ``_n_written > 0`` alone.

        Returns
        -------
        xarray.DataArray
            Dask-backed, reading from disk, with the on-disk chunking.
        """
        if not self._n_written:
            raise RuntimeError(f"finalise() called but no regions were written to {self.path}")

        covered = 0
        for start, end in sorted(self._regions):
            if start != covered:
                raise RuntimeError(
                    f"ID field regions written to {self.path} do not tile [0, {self._n_time}) along "
                    f"{self.timedim}: {'gap' if start > covered else 'overlap'} at index {covered} "
                    f"(next region starts at {start}). Written regions: {sorted(self._regions)}"
                )
            covered = end
        if covered != self._n_time:
            raise RuntimeError(
                f"ID field regions written to {self.path} cover [0, {covered}), not the full "
                f"[0, {self._n_time}) along {self.timedim}. Written regions: {sorted(self._regions)}"
            )

        dtypes = datetime_coordinate_dtypes(self._template)
        reopened = open_zarr_with_coordinate_dtypes(self.path, dtypes, consolidated=False, chunks={})[self.name]

        # Drop round-tripped encoding so a later save by the caller does not conflict.
        for coord in reopened.coords:
            reopened[coord].encoding = {}
        reopened.encoding = {}

        logger.info(f"ID field staged to {self.path} in {self._n_written} regions")
        return reopened
