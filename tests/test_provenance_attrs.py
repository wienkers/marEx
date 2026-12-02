"""Software provenance on analysis results and in saved outputs."""

import importlib
import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

import marEx
from marEx.core import add_provenance_attrs
from marEx.core.attrs import MAREX_AUTHOR, MAREX_DOI, MAREX_SOFTWARE_LICENSE, PROVENANCE_ATTR_KEYS

from .track.conftest import CHAIN_KWARGS, _chain_inputs
from .track.volumetric.synthetic import make_inputs, scenarios

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def _assert_provenance(obj):
    expected = {
        "marEx_version": marEx.__version__,
        "marEx_author": MAREX_AUTHOR,
        "marEx_doi": MAREX_DOI,
        "marEx_software_license": MAREX_SOFTWARE_LICENSE,
    }
    assert tuple(expected) == PROVENANCE_ATTR_KEYS
    assert {key: obj.attrs[key] for key in expected} == expected
    assert all(value.isascii() for value in expected.values())
    _assert_no_nested_provenance(obj)


def _assert_no_nested_provenance(obj):
    variables = obj.variables if isinstance(obj, xr.Dataset) else obj.coords
    for name in variables:
        assert not set(PROVENANCE_ATTR_KEYS).intersection(obj[name].attrs), name


def _assert_unstamped_store(path):
    with xr.open_zarr(path, consolidated=False, chunks=None) as ds:
        assert not set(PROVENANCE_ATTR_KEYS).intersection(ds.attrs)
        _assert_no_nested_provenance(ds)


def _check_staging(ds):
    staging_dir = Path(ds.encoding["marex_staging_dir"])
    stores = list(staging_dir.glob("*.zarr"))
    assert stores
    for store in stores:
        _assert_unstamped_store(store)


@pytest.fixture
def field():
    time = pd.date_range("2000-01-01", periods=372, freq="D")
    values = np.random.default_rng(42).normal(size=(time.size, 4, 8)).astype(np.float32)
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [-67.5, -22.5, 22.5, 67.5], "lon": np.arange(8) * 45.0},
        name="temperature",
    ).chunk({"time": 60})


def test_provenance_matches_project_metadata():
    root = Path(__file__).resolve().parents[1]
    citation = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    with (root / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    author = citation["authors"][0]
    assert MAREX_AUTHOR == f"{author['given-names']} {author['family-names']}" == project["authors"][0]["name"]
    assert MAREX_DOI == f"https://doi.org/{citation['doi']}"
    assert MAREX_SOFTWARE_LICENSE == citation["license"] == project["license"]


def test_provenance_reads_runtime_version(monkeypatch, field):
    monkeypatch.setattr(marEx, "__version__", "5.0.1.dev7+gdeadbeef")
    clim = marEx.anomaly.rolling_climatology(field, window_years=1)
    _assert_provenance(clim)
    assert not field.attrs


def test_uninstalled_package_records_unknown_version(monkeypatch):
    def missing_version(name):
        raise importlib.metadata.PackageNotFoundError(name)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(importlib.metadata, "version", missing_version)
            importlib.reload(marEx)
            assert marEx.__version__ == "unknown"
            ds = xr.Dataset()
            assert add_provenance_attrs(ds) is ds
            _assert_provenance(ds)
    finally:
        importlib.reload(marEx)


@pytest.mark.parametrize("window_years, all_nan", [(1, False), (2, True)])
def test_rolling_climatology_provenance(field, window_years, all_nan):
    with xr.set_options(keep_attrs=True):
        clim = marEx.anomaly.rolling_climatology(field, window_years=window_years)
    assert bool(clim.isnull().all().compute()) == all_nan
    _assert_provenance(clim)


def test_standalone_anomaly_provenance(field):
    with xr.set_options(keep_attrs=True):
        clim = marEx.anomaly.smoothed_rolling_climatology(field, window_years=1, smooth_days=3)
        ds = marEx.anomaly.compute_normalised_anomaly(field, window_years=1, smooth_days=3)
    _assert_provenance(clim)
    _assert_provenance(ds)
    assert ds.dat_anomaly.attrs == {}


def test_standalone_extremes_provenance(field):
    with xr.set_options(keep_attrs=True):
        extremes, thresholds = marEx.extremes.identify_extremes(field, "global_percentile", method_percentile="exact")
    _assert_provenance(extremes)
    _assert_provenance(thresholds)


def test_standalone_array_provenance_stays_out_of_dataset_variables(field):
    with xr.set_options(keep_attrs=True):
        clim = marEx.anomaly.smoothed_rolling_climatology(field, window_years=1, smooth_days=3)
        clim = clim.assign_coords(time=field.time)
        anomalies = marEx.anomaly.compute_normalised_anomaly(clim, window_years=1, smooth_days=3)
        extremes = marEx.extremes.identify(clim, "global_percentile", method_percentile="exact", quiet=True)
    _assert_provenance(clim)
    _assert_provenance(anomalies)
    _assert_provenance(extremes)


@pytest.mark.parametrize("compute_mode", ["persist", "lazy", "streaming"])
def test_preprocess_data_provenance(field, tmp_path, compute_mode):
    with xr.set_options(keep_attrs=True):
        ds = marEx.preprocess_data(
            field,
            method_anomaly="detrend_harmonic",
            standardise=True,
            method_extreme="global_percentile",
            method_percentile="exact",
            compute_mode=compute_mode,
            scratch_dir=str(tmp_path),
            quiet=True,
        )
    try:
        assert "thresholds_stn" in ds
        _assert_provenance(ds)
        if compute_mode == "streaming":
            _check_staging(ds)
    finally:
        marEx.clear_staging(ds)


@pytest.mark.parametrize("compute_mode", ["persist", "lazy", "streaming"])
def test_chained_provenance_and_caller_attrs(client, field, tmp_path, compute_mode):
    caller_attrs = {
        "license": "CC-BY-4.0",
        "creator_name": "Data provider",
        "author": "Data author",
        "source": "Synthetic temperature series",
        "references": "Data reference",
        "history": "Generated for testing",
    }
    stale_attrs = dict.fromkeys(PROVENANCE_ATTR_KEYS, "4.0.0")
    modes = {"compute_mode": compute_mode, "scratch_dir": str(tmp_path), "quiet": True}
    with xr.set_options(keep_attrs=True):
        anomalies = marEx.anomaly.compute(field, window_years=1, smooth_days=3, **modes)
        try:
            _assert_provenance(anomalies)
            if compute_mode == "streaming":
                _check_staging(anomalies)
            anomalies.attrs.update(caller_attrs)
            anomalies.attrs.update(stale_attrs)
            detected = marEx.extremes.identify(anomalies, "global_percentile", method_percentile="exact", **modes)
            try:
                _assert_provenance(detected)
                assert {key: detected.attrs[key] for key in caller_attrs} == caller_attrs
                assert {key: anomalies.attrs[key] for key in stale_attrs} == stale_attrs
                if compute_mode == "streaming":
                    _check_staging(detected)

                # The tracker takes a DataArray. Forward dataset metadata explicitly.
                binary = detected.extreme_events.assign_attrs({key: detected.attrs[key] for key in caller_attrs})
                binary.attrs.update(stale_attrs)
                tracked = marEx.tracker(
                    binary, detected.mask, R_fill=0, T_fill=0, area_filter_absolute=1, allow_merging=False, quiet=True
                ).run()
                _assert_provenance(tracked)
                assert {key: tracked.attrs[key] for key in caller_attrs} == caller_attrs
                assert {key: binary.attrs[key] for key in stale_attrs} == stale_attrs
            finally:
                marEx.clear_staging(detected)
        finally:
            marEx.clear_staging(anomalies)


@pytest.mark.parametrize("compute_mode", ["persist", "streaming"])
@pytest.mark.parametrize("grid", ["structured", "unstructured", "volumetric", "regional"])
def test_tracker_provenance(client, field, tmp_path, grid, compute_mode):
    options = {"compute_mode": compute_mode, "temp_dir": str(tmp_path)}
    stale_attrs = dict.fromkeys(PROVENANCE_ATTR_KEYS, "4.0.0")
    with xr.set_options(keep_attrs=True):
        if grid == "volumetric":
            values, meta = scenarios()["merge_then_split"]
            binary, wet, bounds, areas = make_inputs(values, **meta["make_inputs"])
            tr = marEx.tracker(
                binary.assign_attrs(stale_attrs),
                wet,
                R_fill=0,
                T_fill=0,
                dimensions={"z": "depth"},
                regional_mode=True,
                coordinate_units="degrees",
                layer_bounds=bounds,
                cell_areas=areas,
                volume_filter_absolute=1.0,
                quiet=True,
                **options,
            )
            assert not set(PROVENANCE_ATTR_KEYS).intersection(tr.data_attrs)
        elif grid == "unstructured":
            binary, mask, neighbours, areas = _chain_inputs()
            tr = marEx.tracker(binary, mask, neighbours=neighbours, cell_areas=areas, **CHAIN_KWARGS, **options)
        else:
            binary = field.isel(time=slice(0, 6)) > 0.0
            if grid == "regional":
                tr = marEx.regional_tracker(
                    binary.isel(lon=slice(1, 5)),
                    R_fill=0,
                    T_fill=0,
                    coordinate_units="degrees",
                    area_filter_absolute=1,
                    allow_merging=False,
                    quiet=True,
                    **options,
                )
            else:
                tr = marEx.tracker(
                    binary.assign_attrs(stale_attrs),
                    R_fill=0,
                    T_fill=0,
                    area_filter_absolute=1,
                    allow_merging=True,
                    checkpoint="save",
                    quiet=True,
                    **options,
                )
        if grid == "regional":
            events = tr.run()
            merges = None
        else:
            events, merges = tr.run(return_merges=True)
    try:
        _assert_provenance(events)
        if merges is not None:
            _assert_provenance(merges)
        if compute_mode == "streaming":
            _check_staging(events)
        if grid == "structured":
            _assert_unstamped_store(Path(tr.scratch_dir) / "marEx_checkpoint_proc_bin.zarr")
    finally:
        marEx.clear_staging(events)


@pytest.mark.parametrize("storage", ["zarr", "netcdf4", "netcdf3"])
def test_provenance_round_trip(field, tmp_path, storage):
    ds = marEx.anomaly.compute_normalised_anomaly(field, window_years=1, smooth_days=3)
    clim = marEx.anomaly.rolling_climatology(field, window_years=1)
    if storage == "zarr":
        path = tmp_path / "anomalies.zarr"
        ds.to_zarr(path)
        reopened = xr.open_zarr(path)
        da_path = tmp_path / "clim.zarr"
        clim.to_zarr(da_path)
        reopened_da = xr.open_zarr(da_path)[clim.name]
    else:
        path = tmp_path / "anomalies.nc"
        engine, format_name = ("netcdf4", "NETCDF4") if storage == "netcdf4" else ("scipy", "NETCDF3_CLASSIC")
        ds.to_netcdf(path, engine=engine, format=format_name)
        reopened = xr.open_dataset(path, engine=engine)
        da_path = tmp_path / "clim.nc"
        clim.to_netcdf(da_path, engine=engine, format=format_name)
        reopened_da = xr.open_dataarray(da_path, engine=engine)
    with reopened, reopened_da:
        _assert_provenance(reopened)
        _assert_provenance(reopened_da)
