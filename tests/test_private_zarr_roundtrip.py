"""Dtype and metadata invariants for the private Zarr storage routes."""

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from marEx.core.compute_mode import (
    Materialiser,
    datetime_coordinate_dtypes,
    open_zarr_with_coordinate_dtypes,
    prepare_zarr_datetime_coords,
)
from marEx.core.encoding import write_zarr

_LIMITS = np.iinfo(np.int64)
COUNTS = np.array([_LIMITS.min, _LIMITS.min + 1, -3, 0, 16_777_217, 2**53 + 1, _LIMITS.max], dtype=np.int64)
PACKED_ENCODING = {"dtype": "float32", "scale_factor": 0.1, "add_offset": 1.0, "_FillValue": -3, "units": "days"}


def _round_trip(source):
    store = zarr.storage.MemoryStore()
    dtypes = datetime_coordinate_dtypes(source)
    write_zarr(prepare_zarr_datetime_coords(source), store, mode="w", consolidated=False)
    return open_zarr_with_coordinate_dtypes(store, dtypes, consolidated=False, chunks={}), store


def _assert_timedelta(result, source):
    assert result.dtype == source.dtype
    expected = source.data.compute() if source.chunks is not None else source.data
    actual = result.data.compute() if result.chunks is not None else result.data
    np.testing.assert_array_equal(actual.view("i8"), expected.view("i8"))
    assert result.attrs == source.attrs
    assert result.encoding == {}


def test_private_timedeltas_round_trip_as_integer_counts():
    coords = {"step": ("step", COUNTS.view("timedelta64[ms]"))}
    for unit in ("s", "ms", "us", "ns", "Y", "M", "W", "D", "h", "m", "ps", "fs", "as"):
        counts = COUNTS if unit in ("s", "ms", "us", "ns") else np.array([_LIMITS.min, -3, -1, 0, 1, 2, 3], dtype=np.int64)
        values = da.from_array(counts.view(f"timedelta64[{unit}]"), chunks=3)
        coords[f"offset_{unit}"] = ("step", values, {"long_name": "sensor offset"})
    source = xr.Dataset(
        {"duration": ("step", da.from_array(COUNTS.view("timedelta64[us]"), chunks=3))},
        coords={**coords, "empty": ("empty", np.array([], dtype="timedelta64[s]"))},
    )
    for var in source.variables.values():
        var.encoding = PACKED_ENCODING.copy()

    reopened, store = _round_trip(source)
    raw = zarr.open_group(store, mode="r")
    assert isinstance(reopened.indexes["step"], pd.TimedeltaIndex)
    for name in source.variables:
        _assert_timedelta(reopened[name], source[name])
        assert reopened[name].chunks == source[name].chunks
        assert source[name].encoding == PACKED_ENCODING
        assert raw[name].dtype == np.dtype("int64")
    np.testing.assert_array_equal(raw["duration"][:], COUNTS)


def test_private_time_metadata_is_driven_by_variable_types():
    time = np.array(["2500-01-01", "NaT", "2500-01-03"], dtype="datetime64[s]")
    cftime = xr.date_range("2001-02-27", periods=3, calendar="360_day", use_cftime=True).values
    packed_attrs = {"scale_factor": 0.1, "add_offset": 1.0, "_FillValue": -3, "missing_value": -1, "_Unsigned": "true"}
    source = xr.Dataset(
        {
            "observed_at": ("time", time),
            "calendar_date": ("time", cftime),
            "time_bnds": (("time", "bnds"), np.arange(6, dtype=np.int32).reshape(3, 2)),
            "days": ("time", np.array([1.23, np.nan, -3.2], dtype=np.float32), {"units": "days"}),
            "flag": ("time", [True, False, True]),
        },
        coords={
            "time": ("time", time, {"bounds": "time_bnds"}),
            "cf_number": ("time", np.arange(3, dtype=np.int32), {"units": "days since 2020-01-01", "calendar": "360_day"}),
            "cf_duration": ("time", np.arange(3, dtype=np.int32), {"units": "days", "dtype": "timedelta64[D]"}),
            "packed": ("time", np.array([-3, -1, 0], dtype=np.int16), packed_attrs),
        },
    ).chunk({"time": 2})
    source.days.encoding = {"dtype": "int16", "scale_factor": 0.1, "_FillValue": -32768}
    source.calendar_date.encoding = {"calendar": "360_day", "units": "days since 2000-01-01", "dtype": "int16"}

    def _forbid_compute(dsk, keys, **kwargs):
        raise AssertionError(f"Unexpected eager Dask compute during store preparation: {keys}")

    with dask.config.set(scheduler=_forbid_compute):
        recorded = datetime_coordinate_dtypes(source)
        _ = prepare_zarr_datetime_coords(source)
    assert recorded == {
        "observed_at": "datetime64[s]",
        "calendar_date": "object",
        "time": "datetime64[s]",
    }
    reopened, _ = _round_trip(source)
    assert isinstance(reopened.indexes["time"], pd.DatetimeIndex)
    assert reopened.time.dtype == reopened.observed_at.dtype == np.dtype("datetime64[s]")
    xr.testing.assert_identical(reopened.compute(), source.compute())
    assert reopened.days.encoding == {}
    assert source.days.encoding["dtype"] == source.calendar_date.encoding["dtype"] == "int16"


def test_private_storage_restores_dtype_units_from_older_xarray():
    counts = np.array([-3, 0, 123, 124], dtype=np.int64)
    source = xr.Dataset(
        {
            # Use fastpath to represent existing data even when new constructors normalise the units.
            name: xr.Variable("time", da.from_array(counts.view(dtype), chunks=2), fastpath=True)
            for name, dtype in (
                ("step", "datetime64[3h]"),
                ("step_td", "timedelta64[3h]"),
                ("month", "timedelta64[M]"),
                ("generic", "timedelta64"),
            )
        }
    )
    reopened, _ = _round_trip(source)
    for name in source:
        assert reopened[name].dtype == source[name].dtype
        assert reopened[name].chunks == source[name].chunks
        np.testing.assert_array_equal(reopened[name].data.compute().view("i8"), counts)


@pytest.mark.parametrize("joint", [False, True], ids=["stage", "stage_many"])
def test_materialiser_round_trips_temporal_data_and_coordinates(tmp_path, joint):
    source = xr.DataArray(da.from_array(COUNTS.view("timedelta64[ns]"), chunks=3), dims="time", name="duration")
    offsets = da.from_array(np.arange(COUNTS.size).view("timedelta64[M]"), chunks=3)
    source = source.assign_coords(offset=("time", offsets), hours=("time", np.arange(COUNTS.size), {"units": "hours"}))
    source.encoding = PACKED_ENCODING.copy()
    materialiser = Materialiser("streaming", tmp_path)
    if joint:
        result, ids = materialiser.stage_many({"duration": source, "ids": source.copy(data=source.data.view("i8"))}, "joint")
        _assert_timedelta(ids.offset, source.offset)
    else:
        result = materialiser.stage(source, "duration")
    assert result.chunks == source.chunks
    assert result.offset.chunks == source.offset.chunks
    _assert_timedelta(result, source)
    _assert_timedelta(result.offset, source.offset)
    xr.testing.assert_identical(result.hours.variable, source.hours.variable)
    assert source.encoding == PACKED_ENCODING
