"""
Materialisation policy (``compute_mode``) for the marEx detection pipeline.

The ``persist``, ``lazy`` and ``streaming`` modes trade memory, recompute and disk I/O
against each other. A :class:`Materialiser` implements each mode through two verbs, one
for each scaling class of intermediate:

``pin``
    Bounded or space-scaled intermediates that would otherwise be recomputed within one
    module. Materialised in ``persist`` mode, skipped otherwise.

``stage``
    Anchors: objects read by two or more downstream consumers, where leaving them lazy
    re-executes the entire upstream graph once per consumer. ``persist`` mode pins them in
    cluster memory. ``streaming`` mode writes them to a Zarr store under a per-run staging
    directory and re-opens them. ``lazy`` mode returns them untouched and recomputes.


"""

import atexit
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Literal, Optional, Tuple, Union

import dask
import numpy as np
import xarray as xr

from ..exceptions import ConfigurationError
from ..logging_config import get_logger
from .encoding import write_zarr

logger = get_logger(__name__)

ComputeMode = Literal["persist", "lazy", "streaming"]

VALID_COMPUTE_MODES = ("persist", "lazy", "streaming")

# Staging directories created by this process, cleaned at interpreter exit as a backstop
# against littering scratch. Deliberately NOT cleaned when preprocess_data returns: in
# streaming mode the returned Dataset is lazy and reads from these stores, so removing
# them before the caller has written its output would break the result.
_STAGING_DIRS: list = []


_CF_DATETIME_UNITS = {
    "D": "days",
    "h": "hours",
    "m": "minutes",
    "s": "seconds",
    "ms": "milliseconds",
    "us": "microseconds",
    "ns": "nanoseconds",
}


def _is_cftime_coord(obj: Union[xr.DataArray, xr.Dataset], name: str, var: xr.Variable) -> bool:
    if name in obj.xindexes and isinstance(obj.indexes[name], xr.CFTimeIndex):
        return True
    if "calendar" in var.encoding or "calendar" in var.attrs:
        return True
    if var.size == 0:
        return False
    sample = var.isel({dim: slice(0, 8) for dim in var.dims}).values.ravel()
    return any(hasattr(item, "calendar") for item in sample)


def prepare_zarr_datetime_coords(ds: xr.Dataset) -> xr.Dataset:
    """Prepare a private Zarr copy of the dataset with fresh variable encodings."""
    coords = {}
    data_vars = {}
    prepared = ds.copy(deep=False)
    for name, var in prepared.variables.items():
        kind = var.dtype.kind
        if kind == "M":
            raw_unit, step = np.datetime_data(var.dtype)
            if raw_unit not in _CF_DATETIME_UNITS:
                unit = "s" if raw_unit in ("Y", "M", "W") else "ns"
            else:
                unit = raw_unit
            if unit != raw_unit or step != 1:
                var = var.astype(f"datetime64[{unit}]")
                (coords if name in ds.coords else data_vars)[name] = var
            var.encoding = {"units": f"{_CF_DATETIME_UNITS[unit]} since 1970-01-01", "dtype": np.int64}
        elif kind == "m":
            # A view preserves the integer counts, including NaT, without rescaling or
            # running the CF encoder on units it cannot represent.
            raw = xr.Variable(var.dims, var.data.view("int64"), dict(var.attrs), fastpath=True)
            raw.encoding = {"dtype": np.dtype("int64"), "_FillValue": None}
            (coords if name in ds.coords else data_vars)[name] = raw
        elif kind == "O" and _is_cftime_coord(ds, name, var):
            # With no prescribed units, xarray encodes cftime in integer microseconds,
            # avoiding precision loss from float64 days far from the reference epoch.
            var.encoding = {key: value for key, value in var.encoding.items() if key == "calendar"}
        else:
            var.encoding = {"_FillValue": None} if kind in ("f", "i", "u") and "_FillValue" not in var.attrs else {}
    if coords:
        prepared = prepared.assign_coords(coords)
    if data_vars:
        prepared = prepared.assign(data_vars)
    return prepared


def datetime_coordinate_dtypes(obj: Union[xr.DataArray, xr.Dataset]) -> dict[str, str]:
    """Record temporal coordinate and data dtypes without loading full arrays."""
    variables = (
        obj.variables
        if isinstance(obj, xr.Dataset)
        else {obj.name or "__data__": obj.variable, **{name: coord.variable for name, coord in obj.coords.items()}}
    )
    dtypes = {}
    for name, var in variables.items():
        dtype = var.dtype
        if dtype.kind in ("M", "m"):
            dtypes[name] = dtype.name if np.dtype(dtype.name) == dtype else dtype.str
        elif dtype.kind == "O" and _is_cftime_coord(obj, name, var):
            dtypes[name] = "object"
    return dtypes


def _cf_time_unit(dtype: np.dtype) -> str:
    unit = np.datetime_data(dtype)[0]
    if unit in ("s", "ms", "us", "ns"):
        return unit
    return "s" if unit in ("Y", "M", "W", "D", "h", "m") else "ns"


def _datetime_decoder(dtype: np.dtype):
    if dtype.kind == "O":
        return xr.coders.CFDatetimeCoder(use_cftime=True)
    if dtype.kind == "M":
        return xr.coders.CFDatetimeCoder(use_cftime=False, time_unit=_cf_time_unit(dtype))
    return False


def open_zarr_with_coordinate_dtypes(
    path: Union[str, Path],
    dtypes: Optional[dict[str, str]],
    *,
    raw_store: bool = True,
    exhaustive_dtypes: bool = True,
    **kwargs,
) -> xr.Dataset:
    """Reopen a private store, restoring temporal types from its dtype specification."""
    reopened = xr.open_zarr(
        path,
        decode_times=False,
        decode_timedelta=False,
        mask_and_scale=False,
        use_zarr_fill_value_as_mask=False if raw_store else None,
        **kwargs,
    )
    temporal = {name: np.dtype(spec) for name, spec in (dtypes or {}).items() if name in reopened.variables}
    if not raw_store:
        # Older checkpoints used CF packing and xarray's native timedelta encoding.
        # When the checkpoint recorded its own dtype map, unlisted datetime-like units belong to numeric variables;
        # pre-metadata checkpoints fall back to CF datetime decoding for unlisted variables.
        timedelta_by_dtype = xr.coders.CFTimedeltaCoder(decode_via_units=False, decode_via_dtype=True)
        unlisted_time = False if exhaustive_dtypes else xr.coders.CFDatetimeCoder()
        times = (
            True
            if dtypes is None
            else {name: _datetime_decoder(temporal[name]) if name in temporal else unlisted_time for name in reopened.variables}
        )
        timedeltas = {
            name: xr.coders.CFTimedeltaCoder(time_unit=_cf_time_unit(temporal[name]), decode_via_units=True, decode_via_dtype=True)
            if name in temporal and temporal[name].kind == "m"
            else timedelta_by_dtype
            for name in reopened.variables
        }
        for var in reopened.variables.values():
            if "dtype" in var.attrs:
                var.encoding.pop("dtype", None)
        reopened = xr.decode_cf(reopened, decode_times=times, decode_timedelta=timedeltas, mask_and_scale=True)

    coords = {}
    data_vars = {}
    for name, dtype in temporal.items():
        var = reopened.variables[name]
        if raw_store:
            if dtype.kind == "m":
                var = xr.Variable(var.dims, var.data.view(dtype), dict(var.attrs), fastpath=True)
            else:
                # CF decoding here is isolated so neighbouring numeric variables retain their metadata and values.
                var = var.copy(deep=False)
                var.encoding.pop("dtype", None)
                var = xr.decode_cf(
                    xr.Dataset({name: var}), decode_times=_datetime_decoder(dtype), decode_timedelta=False, decode_coords=False
                ).variables[name]
        if var.dtype.kind == dtype.kind and var.dtype != dtype:
            var = xr.Variable(var.dims, var.data.astype(dtype), dict(var.attrs), fastpath=True)
        (coords if name in reopened.coords else data_vars)[name] = var
    if coords:
        reopened = reopened.assign_coords(coords)
    if data_vars:
        reopened = reopened.assign(data_vars)
    # Align chunked non-dimension coordinates to data_vars chunking so object/auxiliary coords
    # never re-open as a monolithic (nt,) chunk alongside chunked data variables.
    var_chunks: dict[str, tuple[int, ...]] = {}
    for var in reopened.data_vars.values():
        if var.chunks is not None:
            for dim, ch in zip(var.dims, var.chunks):
                var_chunks.setdefault(dim, ch)
    if var_chunks:
        rechunked_coords = {}
        for cname, cvar in reopened.coords.items():
            if cname not in reopened.xindexes and cvar.chunks is not None:
                target = {
                    d: var_chunks[d] for d in cvar.dims if d in var_chunks and cvar.chunks[cvar.dims.index(d)] != var_chunks[d]
                }
                if target:
                    target_chunks = tuple(target.get(d, c) for d, c in zip(cvar.dims, cvar.chunks))
                    rechunked_coords[cname] = xr.Variable(
                        cvar.dims, cvar.data.rechunk(target_chunks), dict(cvar.attrs), fastpath=True
                    )
        if rechunked_coords:
            reopened = reopened.assign_coords(rechunked_coords)
    for var in reopened.variables.values():
        var.encoding = {}
    return reopened


def retile_zarr_coords(ds: xr.Dataset) -> xr.Dataset:
    """Retile irregular lazy coordinate chunks for Zarr, keeping the field's chunks."""
    coords = {}
    for name, var in ds.coords.variables.items():
        if var.chunks is None:
            continue
        widths = {dim: max(sizes) for dim, sizes in zip(var.dims, var.chunks) if len(set(sizes[:-1])) > 1 or sizes[-1] > sizes[0]}
        if widths:
            coords[name] = var.chunk(widths)
    return ds.assign_coords(coords) if coords else ds


def create_staging_dir(scratch_dir: Union[str, Path]) -> Path:
    """
    Create a unique per-run staging directory under ``scratch_dir``.

    Parameters
    ----------
    scratch_dir : str or pathlib.Path
        Parent directory, created if it does not exist. Should be large, transient
        storage (e.g. a scratch filesystem), not a home directory.

    Returns
    -------
    pathlib.Path
        The newly created, empty staging directory.

    Notes
    -----
    Staging directories are unique to each call in each process.
    """
    root = Path(scratch_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"marex_stage_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=False, exist_ok=False)
    _STAGING_DIRS.append(path)
    logger.info(f"Streaming staging directory: {path}")
    return path


def clear_staging(target: Union[str, Path, xr.Dataset]) -> None:
    """
    Remove a staging directory created by ``compute_mode='streaming'``.

    Parameters
    ----------
    target : str or pathlib.Path or xarray.Dataset
        The staging directory, or a Dataset returned by streaming mode (its
        ``marex_staging_dir`` encoding entry is used).

    Notes
    -----
    Idempotent, so clearing an already-removed directory is a no-op. Call this only
    after the returned Dataset has been written out, since in streaming mode it reads
    lazily from the staged stores.
    """
    if isinstance(target, xr.Dataset):
        recorded = target.encoding.get("marex_staging_dir")
        if not recorded:
            # A debug-level no-op here would be silent about a real leak: operations like
            # `xr.merge`/`xr.concat` drop Dataset-level `encoding` (unlike `attrs`), so a
            # streaming result passed through one loses its only handle on the staging dir.
            logger.warning("Dataset carries no marex_staging_dir encoding entry; nothing to clear")
            return
        path = Path(recorded)
    else:
        path = Path(target)

    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        logger.debug(f"Cleared staging directory: {path}")
    if path in _STAGING_DIRS:
        _STAGING_DIRS.remove(path)


@atexit.register
def _clear_all_staging() -> None:  # pragma: no cover - runs at interpreter shutdown
    """Remove any staging directories this process created but did not clear."""
    for path in list(_STAGING_DIRS):
        clear_staging(path)


class Materialiser:
    """
    Decide how a pipeline intermediate is materialised, per :data:`ComputeMode`.

    Parameters
    ----------
    mode : {'persist', 'lazy', 'streaming'}
        Materialisation policy. See the module docstring for the trilemma.
    staging_dir : pathlib.Path, optional
        Directory for staged zarr stores. Required when ``mode='streaming'``; ignored
        otherwise. Use :func:`create_staging_dir` to build one.

    Raises
    ------
    ConfigurationError
        If ``mode`` is not a valid compute mode, or if ``mode='streaming'`` without a
        ``staging_dir``.

    Examples
    --------
    >>> m = Materialiser("lazy")
    >>> m.is_lazy
    True
    """

    def __init__(self, mode: ComputeMode, staging_dir: Optional[Path] = None) -> None:
        """Validate the mode and record it with its staging directory."""
        if mode not in VALID_COMPUTE_MODES:
            raise ConfigurationError(
                f"Unknown compute_mode '{mode}'",
                details="Invalid compute_mode parameter",
                suggestions=[
                    "Use 'persist' (default) when the data fits in aggregate cluster RAM",
                    "Use 'lazy' to return an unmaterialised Dataset, accepting recompute per consumer",
                    "Use 'streaming' with scratch_dir set for inputs larger than cluster RAM",
                ],
                context={"provided_mode": str(mode), "valid_modes": list(VALID_COMPUTE_MODES)},
            )
        if mode == "streaming" and staging_dir is None:
            raise ConfigurationError(
                "compute_mode='streaming' requires scratch_dir",
                details="Streaming mode stages shared intermediates to a zarr store on disk",
                suggestions=[
                    "Pass scratch_dir pointing at large transient storage, e.g. a scratch filesystem",
                    "Use compute_mode='lazy' if no scratch space is available",
                ],
                context={"provided_mode": str(mode)},
            )
        self.mode: ComputeMode = mode
        self.staging_dir = staging_dir
        # Arrays this Materialiser has written to a staging store, keyed by the name they
        # were staged under. Holds a strong reference deliberately: `stage`'s already-staged
        # check is an identity test, and a dead weakref would let id() be reused. The values
        # are lazy zarr-backed arrays (a task graph, not data), so the cost is negligible.
        self._staged: dict = {}

    def __repr__(self) -> str:
        """Return an unambiguous representation naming the mode and staging directory."""
        return f"Materialiser(mode={self.mode!r}, staging_dir={self.staging_dir!r})"

    @property
    def is_lazy(self) -> bool:
        """bool: True when this mode leaves intermediates unmaterialised in cluster RAM."""
        return self.mode != "persist"

    @property
    def is_streaming(self) -> bool:
        """True when intermediates stay on disk, reducing memory pinning."""
        return self.mode == "streaming"

    def pin(self, *objs: Any) -> Tuple[Any, ...]:
        """
        Materialise bounded intermediates. A no-op outside ``persist`` mode.

        Parameters
        ----------
        *objs
            Dask collections (or xarray objects wrapping them).

        Returns
        -------
        tuple
            The objects, materialised in ``persist`` mode and untouched otherwise.
        """
        if self.mode == "persist":
            return dask.persist(*objs)
        return objs

    def pin_one(self, obj: Any) -> Any:
        """
        :meth:`pin` for a single object.

        Parameters
        ----------
        obj
            A dask collection, or an xarray object wrapping one.

        Returns
        -------
        object
            The object, materialised in ``persist`` mode and untouched otherwise.
        """
        (out,) = self.pin(obj)
        return out

    def pin_bounded(self, obj: Any) -> Any:
        """
        Pin an intermediate whose size does not grow with the time axis, in ``streaming`` too.

        For objects bounded by ``cycle x space`` (a threshold), not by ``time x space``.
        Pinned in ``persist`` and ``streaming`` modes; a no-op in ``lazy`` mode.

        Parameters
        ----------
        obj
            A dask collection, or an xarray object wrapping one.

        Returns
        -------
        object
            The object, materialised unless in ``lazy`` mode.
        """
        if self.mode == "lazy":
            return obj
        return obj.persist()

    def stage(self, obj: xr.DataArray, label: str, preserve_chunks: bool = False) -> xr.DataArray:
        """
        Anchor an object that several downstream consumers read.

        Parameters
        ----------
        obj : xarray.DataArray
            The array to anchor.
        label : str
            Short identifier used for the staged store and its variable in streaming
            mode. The variable key gains leading underscores to avoid coordinate or
            dimension names.
        preserve_chunks : bool, default False
            In ``streaming`` mode only, restore ``obj``'s chunk layout after staging if
            ``_stage_to_zarr``'s uniform rechunk changed it. With ``False``, staging may change
            chunk layout. Pass ``True`` when downstream logic depends on chunk boundaries (e.g. the
            tracker's merge loop).

        Returns
        -------
        xarray.DataArray
            In ``persist`` mode the RAM-pinned array; in ``streaming`` mode a lazy array
            re-opened from a scratch zarr; in ``lazy`` mode ``obj`` unchanged.
        """
        if self.mode == "persist":
            return obj.persist()
        if self.mode == "lazy":
            return obj
        if self._staged.get(label) is obj:
            # `obj` IS the array this Materialiser wrote to `<label>.zarr` and re-opened.
            # It is already disk-anchored, so re-staging would re-run the graph that
            # reads the store only to write the same bytes back over it. Identity, not
            # equality: a derived array must still be staged on its own.
            return obj
        self._reject_relabel(label, obj)
        staged = self._stage_to_zarr(obj, label)
        if preserve_chunks and obj.chunks is not None and staged.chunks is not None and staged.chunks != obj.chunks:
            staged = staged.chunk(dict(zip(obj.dims, obj.chunks)))
        self._staged[label] = staged
        return staged

    def _reject_relabel(self, label: str, obj: Any) -> None:
        """
        Refuse to stage a *different* array under a name already in use.

        Staging writes ``<staging_dir>/<label>.zarr`` with ``mode="w"``. Doing that twice
        under one label silently rewrites the store that the FIRST staged array is still
        lazily reading, so that array starts returning the second one's bytes -- wrong
        answers, no error. The registry makes this worse rather than better, because it
        holds a strong reference that keeps the stale array alive to be read.

        No caller does this today (every label is staged at exactly one site, and the two
        `thresholds` sites are mutually exclusive methods). The hazard is real for any
        caller that stages inside a loop -- e.g. the unstructured merge loop, which would
        want a per-iteration array. Such a caller must pass a per-iteration label; this
        turns the silent corruption into an immediate, explanatory failure.
        """
        previous = self._staged.get(label)
        if previous is None or previous is obj:
            return
        raise ConfigurationError(
            f"Materialiser.stage({label!r}) called with a different array than the one already staged",
            details=(
                "Staging writes <staging_dir>/<label>.zarr with mode='w'. Re-using a label for a "
                "different array overwrites the store the earlier array still reads from, which "
                "silently changes its values rather than raising."
            ),
            suggestions=[
                f"Give each staged array its own label, e.g. append a loop iteration index: '{label}_iter0', '{label}_iter1', ...",
                "If the earlier array is genuinely dead, drop it from the registry before re-staging",
            ],
            context={"label": label},
        )

    def stage_many(self, objs: dict, label: str, preserve_chunks: bool = False) -> Tuple[xr.DataArray, ...]:
        """
        Materialise several arrays from one graph together.

        :meth:`stage` called once per array would execute that shared graph once per
        array. In ``marEx.track.morphology``'s absolute-threshold filter, one per-slice labelling
        pass gives the keep-mask and the area census. Staging them separately labels every slice
        twice.

        Parameters
        ----------
        objs : dict of str to xarray.DataArray
            Arrays to anchor together, keyed by the variable name to store them under.
        label : str
            Short identifier for the shared store, and the key each array is registered
            under for :meth:`stage`'s already-staged check.
        preserve_chunks : bool, default False
            As :meth:`stage`, applied to each array independently.

        Returns
        -------
        tuple of xarray.DataArray
            The arrays in ``objs`` order, anchored per the mode.
        """
        if self.mode == "persist":
            return dask.persist(*objs.values())
        if self.mode == "lazy":
            return tuple(objs.values())

        logger.info(f"Staging {list(objs)} jointly as '{label}'")
        reopened = self._write_and_reopen(xr.Dataset({name: obj.rename(name) for name, obj in objs.items()}), label)

        out = []
        for name, source in objs.items():
            staged = self._restore(reopened[name], source)
            if preserve_chunks and source.chunks is not None and staged.chunks is not None and staged.chunks != source.chunks:
                staged = staged.chunk(dict(zip(source.dims, source.chunks)))
            # Registered under the VARIABLE name, not `label`: the caller that re-anchors
            # one of these (the tracker re-staging data_bin_filtered) names the array, not
            # the joint store, so that call short-circuits instead of re-writing.
            self._reject_relabel(name, staged)
            self._staged[name] = staged
            out.append(staged)
        return tuple(out)

    def _stage_to_zarr(self, obj: xr.DataArray, label: str) -> xr.DataArray:
        """
        Write ``obj`` to a zarr store under the staging directory and re-open it.

        Re-opening with ``chunks={}`` restores the on-disk chunking, which is the dask
        chunking the array was written with, so downstream chunk assumptions still hold.
        """
        if self.staging_dir is None:  # pragma: no cover - guaranteed by __init__
            raise ConfigurationError(
                "Streaming materialiser has no staging directory",
                details="Internal invariant violated: staging_dir is None in streaming mode",
                suggestions=["Construct the Materialiser via preprocess_data(compute_mode='streaming', scratch_dir=...)"],
            )

        name = label
        while name in obj.coords or name in obj.dims:
            name = f"_{name}"
        logger.info(f"Staging '{label}' to {self.staging_dir / f'{label}.zarr'}")
        return self._restore(self._write_and_reopen(obj.to_dataset(name=name), label)[name], obj)

    def _write_and_reopen(self, ds: xr.Dataset, label: str) -> xr.Dataset:
        """
        Write ``ds`` to ``<staging_dir>/<label>.zarr`` and re-open it lazily.

        Re-opening with ``chunks={}`` restores the on-disk chunking, which is the dask
        chunking the dataset was written with, so downstream chunk assumptions still hold.
        Writing every variable in ONE call is what makes :meth:`stage_many` execute a
        shared upstream graph once rather than once per variable.
        """
        if self.staging_dir is None:  # pragma: no cover - guaranteed by __init__
            raise ConfigurationError(
                "Streaming materialiser has no staging directory",
                details="Internal invariant violated: staging_dir is None in streaming mode",
                suggestions=["Construct the Materialiser via preprocess_data(compute_mode='streaming', scratch_dir=...)"],
            )
        path = self.staging_dir / f"{label}.zarr"

        # Zarr requires uniform chunk sizes (a smaller FINAL chunk is allowed). Several
        # anomaly methods leave ragged chunking behind -- the fixed_baseline groupby
        # produces e.g. (30, 30, ..., 6, 24, 30, ...) along time -- and `to_zarr` rejects
        # that outright. `persist` mode never hits it because it never writes to disk, so
        # this is a failure mode unique to staging. Rechunking to the largest chunk per
        # dimension is value-neutral: it changes task granularity only, and the array is
        # re-opened with the on-disk chunking immediately below anyway.
        uniform: dict = {}
        for variable in ds.data_vars.values():
            if variable.chunks is None:
                continue
            for dim, sizes in zip(variable.dims, variable.chunks):
                uniform[dim] = max(uniform.get(dim, 0), max(sizes))
        for variable in ds.coords.values():
            if variable.chunks is None:
                continue
            for dim, sizes in zip(variable.dims, variable.chunks):
                if dim not in uniform:
                    uniform[dim] = max(sizes)
        if uniform:
            ds = ds.chunk(uniform)

        # write_zarr drops the stale `chunks` and codec encoding carried in from an upstream
        # open_zarr. Unconsolidated: the store is private and short-lived, and zarr-python 3
        # warns on every consolidated format-3 write that consolidation is outside the spec.
        dtypes = datetime_coordinate_dtypes(ds)
        ds = prepare_zarr_datetime_coords(ds)
        write_zarr(ds, path, mode="w", consolidated=False)
        return open_zarr_with_coordinate_dtypes(path, dtypes, consolidated=False, chunks={})

    @staticmethod
    def _restore(reopened: xr.DataArray, obj: xr.DataArray) -> xr.DataArray:
        """Make a re-opened array substitutable for the one that was staged."""
        # Restore coordinates omitted from the store or normalised by a pandas index.
        coords = {
            name: coord.variable
            for name, coord in obj.coords.items()
            if name not in reopened.coords or (coord.dtype.kind in ("M", "m") and reopened[name].dtype != coord.dtype)
        }
        if coords:
            reopened = reopened.assign_coords(coords)

        # Drop the round-tripped encoding: re-writing a coordinate that arrived with CF
        # encoding (notably `time`) otherwise conflicts when the caller saves the output.
        for coord in reopened.coords:
            reopened[coord].encoding = {}
        reopened.encoding = {}

        reopened.attrs.update(obj.attrs)

        # The private store key can differ from the original name, including when
        # that name is None. Preserve it for downstream xarray operations.
        reopened.name = obj.name
        return reopened
