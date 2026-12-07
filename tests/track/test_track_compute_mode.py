"""``compute_mode`` on the tracker: selection, persist/streaming bit-identity, staging lifetime, pinned bytes,
persist graph shape and driver memory.

Laziness is asserted by BYTES handed to ``persist`` (``PersistRecorder``), never by
``is_dask_collection``: an array is still a dask collection after ``.persist()``. Every
streaming bound is paired with a persist control on the same recorder, so a recorder that sees
nothing cannot make a bound pass.

The graph-shape bounds are a tripwire for what values are blind to: an all-to-all rechunk once
shipped while every value test was green. If a change moves them, understand it and update them
deliberately, never just to pass.
"""

from __future__ import annotations

import gc
import sys
import warnings
import weakref
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from dask.callbacks import Callback

import marEx
from marEx.core.compute_mode import Materialiser, prepare_zarr_datetime_coords
from marEx.core.encoding import write_zarr
from marEx.exceptions import ConfigurationError
from marEx.track import merge_split as _merge_split
from marEx.track.morphology import refresh_dask_graph
from marEx.track.region_writer import ObjectIDRegionWriter

from .._recorders import PersistRecorder
from ..conftest import released
from .conftest import (
    CHUNK_SIZE,
    MODE_KWARGS,
    THREADED,
    UNSTRUCTURED_KWARGS,
    UNSTRUCTURED_MERGING_KWARGS,
    assert_no_failures,
    check,
    on_client,
    open_gridded,
    open_unstructured,
    open_unstructured_merging,
    tile_to,
)
from .mre_mesh import tracker_inputs

# Measured at dd43301 (464 rechunk keys) with a +2 margin. The transpose bound was raised from 50
# when global_ID and presence moved to arrays anchored on the cluster (one new transpose layer) and
# centroid's anchoring moved (two), each one anchored leaf per time chunk: measured 96, +2.
EXPECTED_MAX_RECHUNK = 466
EXPECTED_MAX_TRANSPOSE = 98


def _identical(stream, persist, label):
    """No tolerance: assert_identical on the events (attrs dropped) and on the merges."""
    stream_events, stream_merges = stream
    persist_events, persist_merges = persist
    xr.testing.assert_identical(stream_events.drop_attrs(deep=False), persist_events.drop_attrs(deep=False))
    xr.testing.assert_identical(stream_merges, persist_merges)


def _run_pair(data_bin, mask, tmp_path, label, **kwargs):
    """Persist and streaming on the SAME chunking, both computed: ((events, merges), (events, merges)).

    Matching chunking matters: the gridded merge loop's end-of-chunk consolidation is boundary
    dependent, so streaming at one chunking against persist at another could legitimately differ.
    """
    kwargs = {**MODE_KWARGS, **kwargs}
    events, merges = marEx.tracker(data_bin, mask, **kwargs).run(return_merges=True)
    persist = (events.compute(), merges.compute())
    del events, merges
    events, merges = marEx.tracker(data_bin, mask, compute_mode="streaming", temp_dir=str(tmp_path / label), **kwargs).run(
        return_merges=True
    )
    try:
        stream = (events.compute(), merges.compute())
    finally:
        marEx.clear_staging(events)
    return persist, stream


def test_compute_mode_selection(client, tmp_path):
    """persist is the default; streaming needs and builds a staging dir; unstructured is accepted under streaming."""
    ds = open_gridded()
    data_bin = ds.extreme_events.chunk(CHUNK_SIZE)
    failures = []

    def materialiser():
        assert Materialiser("streaming", tmp_path / "m").is_streaming is True
        assert Materialiser("persist").is_streaming is False
        assert Materialiser("lazy").is_streaming is False

    def default():
        tr = marEx.tracker(data_bin, ds.mask, **MODE_KWARGS)
        assert tr.compute_mode == "persist"
        assert tr.materialiser.is_streaming is False

    def streaming():
        tr = marEx.tracker(data_bin, ds.mask, compute_mode="streaming", temp_dir=str(tmp_path / "s"), **MODE_KWARGS)
        assert tr.materialiser.is_streaming is True
        assert tr.staging_dir is not None and Path(tr.staging_dir).exists()

    def unstructured():
        # Unstructured input used to be rejected under streaming; the merge/split core is threaded now.
        u = open_unstructured()
        tr = marEx.tracker(
            u.extreme_events.chunk({"time": 2, "ncells": -1}),
            u.mask,
            R_fill=2,
            area_filter_quartile=0.5,
            compute_mode="streaming",
            temp_dir=str(tmp_path / "u"),
            neighbours=u.neighbours,
            cell_areas=u.cell_areas,
            **{k: v for k, v in UNSTRUCTURED_KWARGS.items() if k != "regional_mode"},
        )
        assert tr.materialiser.is_streaming is True
        assert tr.unstructured_grid is True

    # Each row on the scheduler it ran on before the consolidation.
    for name, row in (("materialiser", materialiser), ("default", default), ("streaming", streaming)):
        with dask.config.set(THREADED):
            check(failures, name, row)
    check(failures, "unstructured", unstructured)
    assert_no_failures(failures)


def test_streaming_retiles_time_chunking(tmp_path):
    """(5, ..., 5, 2) is accepted as is; a genuinely ragged chunking is re-tiled once to a uniform width."""
    ds = open_gridded()
    n_time = ds.sizes["time"]
    uniform = ds.extreme_events.chunk({"time": 5, "lat": -1, "lon": -1})
    assert n_time % 5 != 0, "fixture must not divide evenly, so a smaller final chunk exists"
    tr = marEx.tracker(uniform, ds.mask, compute_mode="streaming", temp_dir=str(tmp_path / "u"), **MODE_KWARGS)
    assert tr.materialiser.is_streaming is True

    ragged = tuple([3, 5] * ((n_time // 8) + 1))[: n_time // 8 * 2]
    if n_time - sum(ragged) > 0:
        ragged = ragged + (n_time - sum(ragged),)
    assert sum(ragged) == n_time and len(ragged) > 1
    data_bin = ds.extreme_events.chunk({"lat": -1, "lon": -1}).chunk({"time": ragged})
    tr = marEx.tracker(data_bin, ds.mask, compute_mode="streaming", temp_dir=str(tmp_path / "r"), **MODE_KWARGS)
    time_chunks = tr.data_bin.chunks[tr.data_bin.dims.index("time")]
    assert set(time_chunks[:-1]) == {5} and time_chunks[-1] <= 5
    assert tr.timechunks == 5


@pytest.mark.slow
def test_streaming_staging_lifetime(gridded_mode_pair):
    """The staging dir outlives run(), holds the merge ledger, never reaches a written store, and clear_staging removes it.

    persist with a temp_dir stages nothing. The ledger carries real merges, else every cross-mode
    assert_identical over it compares -1 with -1.
    """
    facts = gridded_mode_pair["facts"]
    assert facts["staging_dir"] is not None, "streaming output must advertise its staging dir"
    assert facts["staging_exists_after_run"], "staging dir must OUTLIVE run(); the result reads from it"
    assert "merge_ledger.zarr" in facts["staging_holds"], f"merge_ledger not staged; staging dir holds {facts['staging_holds']}"
    assert not facts["written_attrs_carry_staging"], "the written store records a staging dir that clear_staging deletes"
    assert not facts["staging_exists_after_clear"], "clear_staging must actually remove the directory"
    assert not facts["persist_staging_attr"] and not facts["persist_staging_encoding"]
    assert not facts["persist_staged_ledgers"], f"persist mode staged {facts['persist_staged_ledgers']}"
    for mode in ("persist", "streaming"):
        ledger = gridded_mode_pair[mode][0].merge_ledger.values
        assert int((ledger > 0).sum()) > 0, f"{mode}: fixture produced no merges, the ledger is all fill"


@pytest.mark.slow
def test_streaming_matches_persist_exactly(gridded_mode_pair):
    """streaming is BIT-IDENTICAL to persist; integer label fields, no tolerance."""
    _identical(gridded_mode_pair["streaming"], gridded_mode_pair["persist"], "mode pair")
    assert gridded_mode_pair["persist"][1].sizes["merge_ID"] > 0, "no merges: the equivalence covers no merge"


@pytest.mark.slow
def test_streaming_pins_far_less_than_persist(gridded_mode_pair):
    """persist pins >= 2 whole int32 fields (the control); streaming stays under 2."""
    facts = gridded_mode_pair["facts"]
    field = facts["field_bytes"]
    assert facts["persist_pinned"] >= 2 * field, (
        f"persist pinned only {facts['persist_pinned']} bytes, less than 2x one int32 field ({field}): "
        "the recorder is not seeing persist's own pins"
    )
    assert facts["stream_pinned"] < 2 * field, (
        f"streaming pinned {facts['stream_pinned']} bytes, more than 2x one int32 field ({field}): "
        "the materialiser is not reaching every site"
    )


@pytest.mark.slow
def test_persist_graph_shape_is_stable(gridded_mode_pair):
    """A rise in n_rechunk is the signature of shredded chunk boundaries."""
    stats = gridded_mode_pair["facts"]["persist_graph"]
    assert stats["n_rechunk"] <= EXPECTED_MAX_RECHUNK, (
        f"rechunk key count rose to {stats['n_rechunk']} (limit {EXPECTED_MAX_RECHUNK}); investigate before updating this bound"
    )
    assert stats["n_transpose"] <= EXPECTED_MAX_TRANSPOSE, (
        f"transpose key count rose to {stats['n_transpose']} (limit {EXPECTED_MAX_TRANSPOSE})"
    )


def _size_one_tail(ds):
    data_bin = ds.extreme_events.isel(time=slice(0, 31)).chunk(CHUNK_SIZE)
    assert data_bin.chunks[0][-1] == 1, "the final chunk must be a single step"
    return data_bin, {}


def _chunk1(ds):
    # 32 chunks: the merge loop flushes at chunk_idx 10 and 20 (>= 21 chunks needed for two flushes).
    data_bin = ds.extreme_events.chunk({"time": 1, "lat": -1, "lon": -1})
    assert len(data_bin.chunks[0]) >= 21
    return data_bin, {}


def _whole(ds):
    data_bin = ds.extreme_events.chunk({"time": -1, "lat": -1, "lon": -1})
    assert len(data_bin.chunks[0]) == 1
    return data_bin, {}


def _trigger(ds):
    # 21 steps at chunk 5 with T_fill=4 (depth 2): dask_image's overlap rebalancing used to hand back
    # (5, 5, 5, 4, 2), which zarr rejects, and the streaming run died mid-merge.
    data_bin = tile_to(ds.extreme_events, 21).chunk({"time": 5, "lat": -1, "lon": -1})
    return data_bin, {"T_fill": 4}


@pytest.mark.slow
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_size_one_tail, id="size_one_tail"),
        pytest.param(_chunk1, id="chunk1"),
        pytest.param(_whole, id="whole"),
        pytest.param(_trigger, id="trigger_21x5_T4"),
    ],
)
def test_streaming_matches_persist_across_time_chunkings(layout, client, tmp_path):
    """Bit-identity at a size-one final chunk, two periodic flushes, a single finalise write, and the realignment trigger."""
    assert on_client(client)
    ds = open_gridded()
    data_bin, overrides = layout(ds)
    persist, stream = _run_pair(data_bin, ds.mask, tmp_path, "stream", **overrides)
    assert stream[0].ID_field.sizes["time"] == data_bin.sizes["time"]
    _identical(stream, persist, layout.__name__)
    assert persist[1].sizes["merge_ID"] > 0, "no merges: the equivalence covers no merge"


@pytest.mark.slow
def test_absolute_filter_labels_once_and_matches_persist(client, tmp_path, monkeypatch):
    """The absolute filter labels every slice ONCE in every mode, and streaming matches persist on that path.

    ``filter_small_objects`` derives the keep-mask and the area census from one ``apply_ufunc`` and
    materialises both together; under streaming that was a no-op pin, so the census ran the pass and
    the stage of the filtered field ran it again. Calls are counted THROUGH A FILE: the wrapper is
    pickled into the ufunc closure, so an in-memory list would be counted on a worker's copy.
    """
    assert on_client(client)
    from marEx.track import morphology

    counter = tmp_path / "labels.count"
    orig = morphology.scipy_label

    def counting(*args, **kwargs):
        with open(counter, "ab") as handle:
            handle.write(b"x")
        return orig(*args, **kwargs)

    monkeypatch.setattr(morphology, "scipy_label", counting)
    ds = open_gridded()
    data_bin = ds.extreme_events.chunk(CHUNK_SIZE)
    kwargs = dict({k: v for k, v in MODE_KWARGS.items() if k != "area_filter_quartile"}, area_filter_absolute=400)

    events, merges = marEx.tracker(data_bin, ds.mask, **kwargs).run(return_merges=True)
    persist = (events.compute(), merges.compute())
    persist_calls = counter.stat().st_size if counter.exists() else 0
    counter.unlink(missing_ok=True)
    events, merges = marEx.tracker(data_bin, ds.mask, compute_mode="streaming", temp_dir=str(tmp_path / "s"), **kwargs).run(
        return_merges=True
    )
    try:
        stream = (events.compute(), merges.compute())
    finally:
        marEx.clear_staging(events)
    streaming_calls = counter.stat().st_size if counter.exists() else 0

    assert persist_calls >= data_bin.sizes["time"], (
        f"the counter saw only {persist_calls} labelling calls in persist mode, fewer than the "
        f"{data_bin.sizes['time']} slices: the patch is not reaching the ufunc body"
    )
    assert streaming_calls <= persist_calls, (
        f"streaming labelled {streaming_calls} slices against persist's {persist_calls}: the joint "
        "materialisation of (keep-mask, area census) is not shared under streaming"
    )
    _identical(stream, persist, "absolute filter")
    assert persist[1].sizes["merge_ID"] > 0, "no merges: the equivalence covers no merge"


@pytest.mark.slow
def test_no_merging_path_matches_and_pins_nothing(client, tmp_path):
    """``allow_merging=False`` (objects.py's ``elif time_connectivity:`` branch): identical, and streaming pins no field.

    N_events_final is an attr, which the identity check drops, and it is the one output this branch
    can move: streaming reads it as max(labels) off the staged store.
    """
    assert on_client(client)
    ds = open_gridded()
    data_bin = ds.extreme_events.chunk(CHUNK_SIZE)
    field = data_bin.size * 4
    kwargs = dict(MODE_KWARGS, allow_merging=False)

    with PersistRecorder() as persist_rec:
        lazy = marEx.tracker(data_bin, ds.mask, **kwargs).run()
    persist = lazy.compute()
    del lazy
    with PersistRecorder(allow_empty=True) as stream_rec:
        lazy = marEx.tracker(data_bin, ds.mask, compute_mode="streaming", temp_dir=str(tmp_path / "s"), **kwargs).run()
    try:
        stream = lazy.compute()
    finally:
        marEx.clear_staging(lazy)
    del lazy  # a failure's traceback would otherwise keep its futures past the module

    xr.testing.assert_identical(stream.drop_attrs(deep=False), persist.drop_attrs(deep=False))
    assert stream.attrs["N_events_final"] == persist.attrs["N_events_final"], (
        f"event count differs by mode: streaming {stream.attrs['N_events_final']} vs persist {persist.attrs['N_events_final']}"
    )
    assert persist_rec.bytes >= field, (
        f"persist pinned only {persist_rec.bytes} bytes, less than one int32 field ({field}): the recorder sees nothing"
    )
    assert stream_rec.bytes < 0.5 * field, (
        f"streaming with allow_merging=False pinned {stream_rec.bytes} bytes, more than half an int32 field ({field})"
    )


def _array(value):
    import dask.array as dask_array

    return xr.DataArray(dask_array.full((4, 3), value, chunks=(2, 3)), dims=("time", "x"))


def test_materialiser_label_reuse(tmp_path):
    """A staging label may not be reused for a different array.

    ``_stage_to_zarr`` writes ``<staging_dir>/<label>.zarr`` with ``mode="w"``; a second array under
    the same label would rewrite the store the first is still lazily reading.
    """
    failures = []

    def noop():
        mat = Materialiser("streaming", tmp_path / "noop")
        first = mat.stage(_array(1), "field")
        assert mat.stage(first, "field") is first, "re-anchoring the identical staged array must not rewrite the store"

    def rejected():
        mat = Materialiser("streaming", tmp_path / "rejected")
        staged = mat.stage(_array(1), "field")
        with pytest.raises(ConfigurationError, match="different array"):
            mat.stage(_array(2), "field")
        assert int(staged.sum().compute()) == 12, "the first array no longer reads its own values"

    def persist():
        mat = Materialiser("persist")
        mat.stage(_array(1), "field")
        mat.stage(_array(2), "field")  # persist writes no store, so it has no label to collide on

    for name, row in (("noop", noop), ("rejected", rejected), ("persist", persist)):
        check(failures, name, row)
    assert_no_failures(failures)


@pytest.mark.slow
@pytest.mark.smoke
def test_unstructured_streaming_matches_persist(client, tmp_path):
    """streaming is BIT-IDENTICAL to persist on the unstructured merge loop, over many time chunks.

    Many chunks drive the per-iteration staging and the post-merge anchor more than once, and give
    the merge writer both its write branch and its no-merge branch. The persist side carries the
    output invariants of a run that really merges, and the pins captured before the
    writer stopped returning the whole field.
    """
    assert on_client(client)
    data = open_unstructured_merging()
    data_bin = data.extreme_events.chunk({"time": 2, "ncells": -1})
    assert len(data_bin.chunks[0]) >= 20, "many time chunks: drives the merge loop repeatedly"
    common = dict(UNSTRUCTURED_MERGING_KWARGS, neighbours=data.neighbours, cell_areas=data.cell_areas)

    def run():
        # Inside ``released``: a failed run's traceback, and the futures it holds, never leave this frame.
        events, merges = marEx.tracker(data_bin, data.mask, temp_dir=str(tmp_path / "persist"), **common).run(return_merges=True)
        persist = (events.compute(), merges.compute())
        del events, merges
        streaming = marEx.tracker(data_bin, data.mask, compute_mode="streaming", temp_dir=str(tmp_path / "streaming"), **common)
        staging_dir = streaming.staging_dir
        try:
            events, merges = streaming.run(return_merges=True)
            del streaming
            return persist, (events.compute(), merges.compute())
        finally:
            marEx.clear_staging(staging_dir)  # also when the streaming run itself raises

    (persist_events, persist_merges), (stream_events, stream_merges) = released(run, "the persist/streaming pair")

    xr.testing.assert_identical(stream_events.drop_attrs(deep=False), persist_events.drop_attrs(deep=False))
    xr.testing.assert_identical(stream_merges, persist_merges)
    assert stream_events.attrs["N_events_final"] == persist_events.attrs["N_events_final"]

    ev = persist_events
    assert ev.attrs["N_events_final"] == 11
    assert int(ev.ID_field.sum()) == 15288
    assert ev.attrs["total_merges"] > 0 and persist_merges.sizes["merge_ID"] > 0, "the merging fixture produced no merges"
    assert ev.sizes["ID"] == ev.attrs["N_events_final"]
    assert np.issubdtype(ev.ID_field.dtype, np.integer)
    present = ev.presence.values
    assert np.array_equal(present, ev.global_ID.values != 0), "presence does not match global_ID != 0"
    assert (ev.area.values[present] > 0).all(), "an event has non-positive area where present"
    ever = present.any(axis=ev.presence.dims.index("time"))
    assert (ev.time_start.values[ever] <= ev.time_end.values[ever]).all(), "an event starts after it ends"
    centroid = ev.centroid.transpose(*ev.presence.dims, "component").values
    assert not np.isnan(centroid[present]).any(), "a centroid is NaN where its event is present"
    lat, lon = centroid[present][:, 0], centroid[present][:, 1]
    assert (lat >= float(data.lat.min())).all() and (lat <= float(data.lat.max())).all(), "centroid outside lat bounds"
    assert (lon >= float(data.lon.min())).all() and (lon <= float(data.lon.max())).all(), "centroid outside lon bounds"


# ---------------------------------------------------------------------------------------------
# Driver memory. The gridded merge loop computes one time chunk at a time to numpy on the driver;
# only that chunk and its predecessor are needed. Event metadata (time, ID) must stay dask-backed:
# never gathered to the driver as numpy, and under streaming never pinned.
# ---------------------------------------------------------------------------------------------

TIME_CHUNK = 2


def _root(arr):
    """The ndarray that owns ``arr``'s memory (views and slices share it)."""
    while isinstance(arr.base, np.ndarray):
        arr = arr.base
    return arr


class _ChunkCensus:
    """Weakref every chunk the serial merge loop loads; count the live ones at each load."""

    def __init__(self, n_time):
        self.refs, self.live = [], []
        self.active = False
        self.n_time = n_time

    def record(self, out):
        if not (self.active and isinstance(out, xr.DataArray) and isinstance(out.data, np.ndarray)):
            return
        if "time" not in out.dims or out.ndim != 3 or out.sizes["time"] >= self.n_time:
            return
        self.refs.append(weakref.ref(_root(out.data)))
        gc.collect()
        self.live.append(sum(r() is not None for r in self.refs))  # the chunk just loaded still counts


def _has_time_and_id(dims):
    return "time" in dims and "ID" in dims


class _MetadataCensus:
    """Record every (time, ID) array that reaches the driver as numpy, or is pinned, from the clustering step on."""

    def __init__(self):
        self.active = False
        self.entered = False
        self.driver_shapes, self.pinned_shapes, self.driver_named, self.pinned = [], [], [], []

    def array_pinned(self, shape):
        if self.active:
            self.pinned_shapes.append(shape)

    def numpy_result(self, out):
        if self.active and isinstance(out, np.ndarray) and out.ndim >= 2:
            self.driver_shapes.append(out.shape)

    def xr_result(self, out, where):
        if not self.active:
            return
        items = out.data_vars.values() if isinstance(out, xr.Dataset) else [out]
        for v in items:
            if isinstance(v, xr.DataArray) and _has_time_and_id(v.dims) and isinstance(v.data, np.ndarray):
                self.driver_named.append((where, v.name, v.dims, v.shape))

    def persisted(self, objs, where):
        if not self.active:
            return
        for o in objs:
            items = o.data_vars.values() if isinstance(o, xr.Dataset) else [o]
            for v in items:
                if isinstance(v, xr.DataArray) and _has_time_and_id(v.dims):
                    self.pinned.append((where, v.name, v.dims, v.shape))


def _census_run(data_bin, mask, monkeypatch, chunk_census=None, **kwargs):
    """One streaming run under the metadata census and, on the gridded leg, the merge-loop chunk census."""
    from distributed import Client

    census = _MetadataCensus()
    orig = {
        "arr_compute": da.Array.compute,
        "arr_array": da.Array.__array__,
        "xr_compute": xr.DataArray.compute,
        "ds_compute": xr.Dataset.compute,
        "full_like": xr.full_like,
        "dask_persist": dask.persist,
        "da_persist": xr.DataArray.persist,
        "ds_persist": xr.Dataset.persist,
        # Every result the client brings back passes through Client._gather; every persist of a
        # dask Array rebuilds through __dask_postpersist__, including a raw Array.persist.
        "client_gather": Client._gather,
        "postpersist": da.Array.__dask_postpersist__,
    }

    async def client_gather(self, *a, **k):
        out = await orig["client_gather"](self, *a, **k)
        stack = [out]
        while stack:
            r = stack.pop()
            if isinstance(r, (list, tuple)):
                stack.extend(r)
            elif isinstance(r, dict):
                stack.extend(r.values())
            else:
                census.numpy_result(r)
        return out

    def postpersist(self):
        census.array_pinned(self.shape)
        return orig["postpersist"](self)

    def arr_compute(self, *a, **k):
        out = orig["arr_compute"](self, *a, **k)
        census.numpy_result(out)
        return out

    def arr_array(self, *a, **k):
        out = orig["arr_array"](self, *a, **k)
        census.numpy_result(out)
        return out

    def xr_compute(self, *a, **k):
        out = orig["xr_compute"](self, *a, **k)
        census.xr_result(out, "DataArray.compute")
        if chunk_census is not None:
            chunk_census.record(out)
        return out

    def ds_compute(self, *a, **k):
        out = orig["ds_compute"](self, *a, **k)
        census.xr_result(out, "Dataset.compute")
        return out

    def full_like(other, *a, **k):
        out = orig["full_like"](other, *a, **k)
        census.xr_result(out, "full_like")
        return out

    def dask_persist(*objs, **k):
        census.persisted(objs, "dask.persist")
        return orig["dask_persist"](*objs, **k)

    def da_persist(self, **k):
        census.persisted((self,), "DataArray.persist")
        return orig["da_persist"](self, **k)

    def ds_persist(self, **k):
        census.persisted((self,), "Dataset.persist")
        return orig["ds_persist"](self, **k)

    orig_cluster = _merge_split.cluster_rename_objects_and_props
    orig_merge = _merge_split.split_and_merge_objects

    def cluster(*a, **k):
        census.active = census.entered = True
        return orig_cluster(*a, **k)

    def merge(*a, **k):
        if chunk_census is not None:
            chunk_census.active = True
        try:
            return orig_merge(*a, **k)
        finally:
            if chunk_census is not None:
                chunk_census.active = False

    with monkeypatch.context() as m:
        m.setattr(da.Array, "compute", arr_compute)
        m.setattr(da.Array, "__array__", arr_array)
        m.setattr(xr.DataArray, "compute", xr_compute)
        m.setattr(xr.Dataset, "compute", ds_compute)
        m.setattr(xr, "full_like", full_like)
        m.setattr(dask, "persist", dask_persist)
        m.setattr(xr.DataArray, "persist", da_persist)
        m.setattr(xr.Dataset, "persist", ds_persist)
        m.setattr(Client, "_gather", client_gather)
        m.setattr(da.Array, "__dask_postpersist__", postpersist)
        m.setattr(_merge_split, "cluster_rename_objects_and_props", cluster)
        m.setattr(_merge_split, "split_and_merge_objects", merge)
        # `from dask import persist` binds the original at import time: rebind those names too.
        for name, mod in list(sys.modules.items()):
            if name.startswith("marEx") and getattr(mod, "persist", None) is orig["dask_persist"]:
                m.setattr(mod, "persist", dask_persist)
            if name.startswith("marEx") and getattr(mod, "full_like", None) is orig["full_like"]:
                m.setattr(mod, "full_like", full_like)
        events = marEx.tracker(data_bin, mask, **kwargs).run()
        census.active = False
        if chunk_census is not None:
            events.ID_field.compute()

    n_id, nt = events.sizes["ID"], events.sizes["time"]

    def time_by_id(s):  # inside the clustering step the ID axis carries one padding entry
        return nt in s and (n_id in s or n_id + 1 in s)

    gathered = [s for s in census.driver_shapes if time_by_id(s)]
    pinned = [s for s in census.pinned_shapes if time_by_id(s)]
    backing = {v: type(events[v].data).__name__ for v in events.data_vars if _has_time_and_id(events[v].dims)}
    marEx.clear_staging(events)
    return census, gathered, pinned, backing, n_id


@pytest.mark.parametrize("grid", ["gridded", "unstructured"])
def test_streaming_driver_memory_is_flat_in_nt(grid, client, tmp_path, monkeypatch):
    """At two record lengths: no (time, ID) metadata on the driver or pinned; the gridded loop holds <= 2 chunks."""
    assert on_client(client)
    worst = {}
    for nt in (16, 32) if grid == "gridded" else (50, 100):
        chunk_census = None
        if grid == "gridded":
            ds = open_gridded()
            data_bin = ds.extreme_events.isel(time=slice(0, nt)).chunk({"time": TIME_CHUNK, "lat": -1, "lon": -1})
            kwargs = dict(MODE_KWARGS, compute_mode="streaming", temp_dir=str(tmp_path / f"g{nt}"))
            chunk_census = _ChunkCensus(nt)
        else:
            ds = open_unstructured_merging()
            data_bin = ds.extreme_events.isel(time=slice(0, nt)).chunk({"time": 4, "ncells": -1})
            kwargs = dict(
                UNSTRUCTURED_MERGING_KWARGS,
                compute_mode="streaming",
                temp_dir=str(tmp_path / f"u{nt}"),
                neighbours=ds.neighbours,
                cell_areas=ds.cell_areas,
            )
        census, gathered, pinned, backing, n_id = _census_run(data_bin, ds.mask, monkeypatch, chunk_census, **kwargs)
        assert census.entered, "the clustering step never ran: the census is vacuous"
        assert n_id > 1, "no events: the census is vacuous"
        assert backing and all(b != "ndarray" for b in backing.values()), f"nt={nt}: (time, ID) outputs held as numpy: {backing}"
        assert not gathered, f"nt={nt}: (time, ID) arrays gathered to the driver: {gathered}"
        assert not census.driver_named, f"nt={nt}: numpy-backed (time, ID) built on the driver: {census.driver_named}"
        assert not census.pinned, f"nt={nt}: (time, ID) pinned under streaming: {census.pinned}"
        assert not pinned, f"nt={nt}: (time, ID) dask arrays persisted under streaming: {pinned}"
        if chunk_census is not None:
            assert len(chunk_census.live) == nt // TIME_CHUNK, f"nt={nt}: the loop did not load every chunk: {chunk_census.live}"
            worst[nt] = max(chunk_census.live)
    if grid == "gridded":
        assert worst[16] == worst[32] <= 2, f"live chunk buffers per load grew with nt: {worst}"


def _with_extra_property(object_props):
    ids = object_props["ID"]
    return object_props.assign(temperature=(ids * 0.25 + 1.0).astype(np.float32))


def test_extra_property_is_relabelled_by_lookup(client, tmp_path, monkeypatch):
    """A property other than area and centroid is relabelled by lookup: the value of the object the event held, NaN elsewhere."""
    assert on_client(client)
    orig_cluster = _merge_split.cluster_rename_objects_and_props

    def cluster(object_id_field_unique, object_props, *a, **k):
        return orig_cluster(object_id_field_unique, _with_extra_property(object_props), *a, **k)

    monkeypatch.setattr(_merge_split, "cluster_rename_objects_and_props", cluster)
    ds = open_gridded()
    data_bin = ds.extreme_events.isel(time=slice(0, 16)).chunk({"time": TIME_CHUNK, "lat": -1, "lon": -1})
    failures = []
    for mode in ("persist", "streaming"):

        def row(mode=mode):
            events = marEx.tracker(data_bin, ds.mask, compute_mode=mode, temp_dir=str(tmp_path / mode), **MODE_KWARGS).run()
            try:
                assert list(events.data_vars) == [
                    "ID_field",
                    "global_ID",
                    "area",
                    "centroid",
                    "temperature",
                    "presence",
                    "time_start",
                    "time_end",
                    "merge_ledger",
                ], f"variable order {list(events.data_vars)}"
                got = events["temperature"]
                assert got.dims == ("time", "ID") and got.dtype == np.float32
                global_id = events["global_ID"].values
                assert (global_id > 0).any(), "no event is present anywhere: the lookup is vacuous"
                want = np.where(global_id > 0, (global_id * 0.25 + 1.0).astype(np.float32), np.float32(np.nan))
                np.testing.assert_array_equal(got.values, want, err_msg=f"{mode}: temperature is not the looked-up value")
            finally:
                if mode == "streaming":
                    marEx.clear_staging(events)

        check(failures, mode, row)
    assert_no_failures(failures)


def test_restore_keeps_the_datetime_precision_of_the_staged_array():
    times = np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[ns]")
    staged = xr.DataArray([1, 2], dims="time", coords={"time": times})
    reopened = staged.assign_coords(time=times.astype("datetime64[us]"))
    assert Materialiser._restore(reopened, staged).time.dtype == np.dtype("datetime64[ns]")


@pytest.mark.parametrize(
    ("name", "label", "key"),
    [(None, "field", "field"), ("ID_field", "field", "field"), ("ID_field", "time", "__time"), (None, "x", "_x")],
)
def test_materialiser_uses_a_private_variable_key(tmp_path, name, label, key):
    source = xr.DataArray([[1, 2], [3, 4]], name=name, dims=("time", "x"), coords={"time": [0, 1], "_time": ("time", [2, 3])})
    staged = Materialiser("streaming", tmp_path).stage(source.chunk({"time": 1}), label, preserve_chunks=True)

    store = zarr.open_group(str(tmp_path / f"{label}.zarr"), mode="r")
    assert set(store.array_keys()) == {key, "time", "_time"}
    assert staged.name == name
    xr.testing.assert_identical(staged.compute(), source)


@pytest.fixture(
    params=[
        pytest.param({"_FillValue": np.nan}, id="nan-fill"),
        pytest.param({"_FillValue": 946684800}, id="timestamp-fill"),
        pytest.param({"scale_factor": 2}, id="scale-factor"),
        pytest.param({"add_offset": 1.5}, id="add-offset"),
        pytest.param({"missing_value": 946684800}, id="missing-value"),
        pytest.param({"fill_value": np.nan}, id="zarr-fill"),
    ],
)
def packed_time_encoding(request):
    return {"dtype": np.float32, "units": "seconds since 2000-01-01", **request.param}


def _second_precision_times():
    return np.datetime64("2000-01-01", "s") + np.array([0, 1, 3, 5, 7, 9], dtype="timedelta64[s]")


def test_prepare_zarr_datetime_coords_replaces_inherited_encoding():
    times = _second_precision_times()
    ds = xr.Dataset(coords={"time": times, "observed_at": ("time", times)}).chunk({"time": 2})
    inherited = {
        "dtype": np.float32,
        "units": "seconds since 2000-01-01",
        "_Unsigned": "true",
        "chunks": (6,),
        "filters": ["upstream"],
    }
    for coord in ds.coords.values():
        coord.encoding = inherited.copy()
    prepared = prepare_zarr_datetime_coords(ds)

    for name in ds.coords:
        assert prepared[name].encoding == {"units": "seconds since 1970-01-01", "dtype": np.int64}
        assert ds[name].encoding == inherited
        assert prepared[name].chunks == ds[name].chunks
    xr.testing.assert_identical(prepared, ds)


def _write_regions(writer, values):
    start = 0
    for size in values.chunks[values.get_axis_num("time")]:
        end = start + size
        writer.write(start, end, values.isel(time=slice(start, end)).compute())
        start = end
    return writer.finalise()


@pytest.mark.filterwarnings("error:invalid value encountered in cast:RuntimeWarning")
@pytest.mark.parametrize("route", ["stage", "regions"])
def test_packed_time_round_trips_with_missing_timestamps(tmp_path, route, packed_time_encoding):
    times = _second_precision_times()
    times[-1] = np.datetime64("NaT")
    source = xr.DataArray(np.arange(times.size, dtype=np.int32), dims="time", coords={"time": times}, name="ID_field").chunk(
        {"time": 2}
    )
    source.time.encoding = packed_time_encoding.copy()
    if route == "stage":
        reopened = Materialiser("streaming", tmp_path).stage(source, "field", preserve_chunks=True)
    else:
        writer = ObjectIDRegionWriter(source, tmp_path / "regions.zarr", "time")
        reopened = _write_regions(writer, source)

    xr.testing.assert_identical(reopened.compute(), source.compute())
    assert reopened.time.dtype == times.dtype
    np.testing.assert_array_equal(reopened.time.values, times)
    assert reopened.chunks == source.chunks
    assert source.time.encoding == packed_time_encoding


@pytest.mark.parametrize("time_chunks", [(2, 2, 1), (2, 1, 2)], ids=["uniform", "ragged"])
def test_region_writer_streams_lazy_auxiliary_coordinates(tmp_path, time_chunks):
    times = _second_precision_times()[:5]
    shape = (5, 3)
    stamps = np.datetime64("2001-01-01T00:00:00.001", "ms") + np.arange(np.prod(shape)).reshape(shape)
    stamps[2, 1] = np.datetime64("NaT")
    chunk_reads = []

    def record_read(block):
        chunk_reads.append(block.shape)
        return block

    lazy_stamps = da.from_array(stamps, chunks=(time_chunks, 3)).map_blocks(
        record_read, dtype=stamps.dtype, meta=np.empty((0, 0), dtype=stamps.dtype)
    )
    source = xr.DataArray(
        da.from_array(np.arange(np.prod(shape), dtype=np.int32).reshape(shape), chunks=(2, 3)),
        name="ID_field",
        dims=("time", "x"),
        coords={"time": times, "eager_stamp": ("time", times), "sensor_stamp": (("time", "x"), lazy_stamps)},
    )
    source.encoding["coordinates"] = "sensor_stamp"
    inherited = {"_FillValue": np.nan, "dtype": np.float32}
    source.sensor_stamp.encoding = inherited.copy()
    writer = ObjectIDRegionWriter(source, tmp_path / "regions.zarr", "time")

    def reject_full_array(key, result, *_):
        assert not (isinstance(result, np.ndarray) and result.shape == shape), key

    with dask.config.set(scheduler="synchronous"), Callback(posttask=reject_full_array):
        writer._initialise()
    assert sorted(chunk_reads) == sorted((size, shape[1]) for size in time_chunks)
    assert source.sensor_stamp.encoding == inherited
    assert source.encoding["coordinates"] == "sensor_stamp"

    reopened = _write_regions(writer, source)
    assert reopened.sensor_stamp.chunks == reopened.chunks == source.chunks
    assert reopened.sensor_stamp.dtype == stamps.dtype
    np.testing.assert_array_equal(reopened.sensor_stamp.values, stamps)
    xr.testing.assert_identical(reopened.compute(), source.compute())


def test_region_writer_preserves_raw_cf_coords_and_timedelta_index(tmp_path):
    counts = np.array([np.iinfo(np.int64).min, -3, 0, 16_777_217, 2**53 + 1], dtype="i8")
    offsets = da.from_array(counts.view("timedelta64[ns]"), chunks=(2, 1, 2))
    source = xr.DataArray(
        da.arange(5, chunks=2, dtype=np.int32),
        dims="time",
        name="ID_field",
        coords={
            "time": np.arange(5).view("timedelta64[ms]"),
            "offset": ("time", offsets),
            "raw": ("time", da.arange(5, chunks=(2, 1, 2), dtype=np.int32), {"units": "days", "dtype": "timedelta64[D]"}),
        },
    )
    packed = {"_FillValue": -3, "dtype": "float32", "scale_factor": 0.1}
    source.offset.encoding = packed.copy()
    source.encoding = {"dtype": "int16", "_FillValue": 0}
    result = _write_regions(ObjectIDRegionWriter(source, tmp_path / "regions.zarr", "time"), source)
    assert isinstance(result.indexes["time"], pd.TimedeltaIndex)
    assert result.time.dtype == source.time.dtype
    assert result.offset.dtype == source.offset.dtype
    assert result.offset.chunks == result.raw.chunks == result.chunks == source.chunks
    np.testing.assert_array_equal(result.offset.data.compute().view("i8"), counts)
    xr.testing.assert_identical(result.compute(), source.compute())
    assert result.encoding == result.time.encoding == result.offset.encoding == result.raw.encoding == {}
    assert source.offset.encoding == packed
    assert source.encoding == {"dtype": "int16", "_FillValue": 0}


@pytest.mark.parametrize("mode", ["persist", "streaming"])
def test_a_finer_auxiliary_datetime_coordinate_keeps_its_values(tmp_path, mode):
    """Only what the tracker derives from the time axis takes its precision; a user's own coordinate stays as it came."""
    from tests.track.volumetric.synthetic import make_inputs, scenarios

    binary, meta = scenarios()["one_merge"]
    extremes, wet, bounds, areas = make_inputs(binary, **meta["make_inputs"])
    extremes = extremes.assign_coords(time=extremes.time.values.astype("datetime64[us]"))
    stamps = np.datetime64("1999-01-01T00:00:00.123456789", "ns") + np.arange(extremes.sizes["time"]).astype("timedelta64[D]")
    extremes = extremes.assign_coords(sensor_timestamp=("time", stamps))

    events = marEx.tracker(
        extremes,
        wet,
        layer_bounds=bounds,
        cell_areas=areas,
        R_fill=0,
        T_fill=0,
        dimensions={"time": "time", "z": "depth", "y": "lat", "x": "lon"},
        regional_mode=True,
        coordinate_units="degrees",
        volume_filter_absolute=1.0,
        quiet=True,
        compute_mode=mode,
        temp_dir=str(tmp_path),
    ).run()

    np.testing.assert_array_equal(events.sensor_timestamp.values, stamps)
    assert events.sensor_timestamp.dtype == stamps.dtype
    assert events.time.dtype == extremes.time.dtype
    marEx.clear_staging(events)


def _coordinate_inputs(time_type):
    from .volumetric.synthetic import make_inputs, scenarios

    binary, meta = scenarios()["one_merge"]
    extremes, wet, bounds, areas = make_inputs(binary, **{**meta["make_inputs"], "time_chunk": 2})
    steps = np.arange(extremes.sizes["time"])
    if time_type in ("s", "ms", "ns"):
        start = {"s": "2500-01-01T00:00:01", "ms": "2001-02-27T00:00:00.123", "ns": "2001-02-27T00:00:00.123456789"}
        axis = np.datetime64(start[time_type], time_type) + steps.astype("timedelta64[D]")
    else:
        axis = xr.date_range("2001-02-27", periods=steps.size, calendar=time_type, use_cftime=True)
    stamp_type = {"s": "ms", "ms": "ns", "ns": "s"}.get(time_type, "ns")
    stamps = np.datetime64("1999-02-01T00:00:00.123456789", stamp_type) + steps.astype("timedelta64[D]")
    gregorian = xr.date_range("2001-03-27", periods=steps.size, calendar="gregorian", use_cftime=True)
    extremes = extremes.assign_coords(
        time=axis,
        quality=("time", steps + 1),
        sensor_depth=("time", steps + 11.5),
        sensor_timestamp=("time", stamps),
        gregorian_timestamp=("time", gregorian.values),
    ).chunk({"time": 2})
    return extremes, wet, bounds, areas


def _track_coordinates(extremes, wet, tmp_path, mode, *, regional_mode=True, **kwargs):
    return marEx.tracker(
        extremes,
        wet,
        temp_dir=str(tmp_path),
        compute_mode=mode,
        R_fill=0,
        T_fill=0,
        regional_mode=regional_mode,
        coordinate_units="degrees",
        overlap_threshold=0.1,
        quiet=True,
        **kwargs,
    )


def _with_raw_cf_coords(data, dim):
    count = data.sizes[dim]
    numbers = np.arange(count, dtype=np.int32)
    data = data.assign_coords(
        cf_date=(dim, numbers, {"units": "days since 2020-01-01", "calendar": "360_day"}),
        cf_hours=(dim, numbers, {"units": "hours"}),
        cf_duration=(dim, numbers, {"units": "days", "dtype": "timedelta64[D]"}),
        cf_packed=(
            dim,
            (numbers - 3).astype(np.int16),
            {"scale_factor": 0.1, "add_offset": 1.0, "_FillValue": -3, "missing_value": -1, "_Unsigned": "true"},
        ),
        decoded_float=(dim, (numbers * 0.1234).astype(np.float32)),
    ).chunk({dim: data.chunksizes[dim]})
    data.decoded_float.encoding = {"dtype": "int16", "scale_factor": 0.1}
    return data


_RAW_COORDS = ("cf_date", "cf_hours", "cf_duration", "cf_packed", "decoded_float")


def _assert_raw_cf_coords(actual, expected):
    for name in _RAW_COORDS:
        assert actual[name].dtype == expected[name].dtype
        xr.testing.assert_identical(actual[name].variable, expected[name].variable)


def test_refresh_dask_graph_preserves_name_attrs_and_decoded_values(tmp_path):
    source = xr.DataArray(da.arange(5, chunks=2, dtype=np.int32), dims="time", name="original", attrs={"long_name": "IDs"})
    source = _with_raw_cf_coords(source, "time").assign_coords(temp=("time", da.arange(5, chunks=(2, 1, 2))))
    result = refresh_dask_graph(source, str(tmp_path / "refresh.zarr"))
    assert result.name == source.name == "original"
    assert result.temp.chunks == result.chunks == source.chunks
    assert result.encoding == result.decoded_float.encoding == {}
    assert source.decoded_float.encoding == {"dtype": "int16", "scale_factor": 0.1}
    xr.testing.assert_identical(result.compute(), source.compute())


def test_legacy_checkpoint_keeps_numeric_cf_coords_and_decodes_packing(tmp_path):
    extremes, wet, _, _ = _coordinate_inputs("s")
    extremes = extremes.any("depth").drop_vars(["sensor_timestamp", "gregorian_timestamp"])
    nums = np.arange(extremes.sizes["time"], dtype=np.int32)
    duration = (5 * nums).astype(np.int64).view("timedelta64[ms]")
    extremes = extremes.assign_coords(known_offset=("time", duration))
    tracker = _track_coordinates(extremes, wet.any("depth"), tmp_path, "persist", area_filter_absolute=1)
    source = extremes.assign_coords(
        recorded_offset=("time", duration),
        packed=("time", nums.astype(np.float32) * np.float32(0.5)),
        cf_date=("time", nums, {"units": "days since 2020-01-01", "calendar": "360_day"}),
        cf_days=("time", nums, {"units": "days"}),
    ).chunk({"time": 2})
    source.packed.encoding = {"dtype": "int16", "scale_factor": np.float32(0.5), "_FillValue": -32768}
    source.known_offset.encoding = {"units": "milliseconds", "dtype": "int64"}
    source.time.encoding = {"units": "seconds since 1970-01-01", "dtype": "int64"}
    ds = source.to_dataset(name="data_bin_preproc")
    ds.attrs["marex_datetime_coordinate_dtypes"] = {"time": "datetime64[s]"}
    path = str(tmp_path / "legacy.zarr")
    write_zarr(ds, path, mode="w", zarr_format=2, consolidated=True)

    reopened = tracker._load_preprocess_checkpoint(path)
    assert reopened.time.dtype == source.time.dtype
    for name in ("cf_date", "cf_days", "known_offset", "recorded_offset"):
        assert reopened[name].dtype == source[name].dtype
        xr.testing.assert_identical(reopened[name].variable, source[name].variable)
    with xr.open_zarr(path, decode_times=False, decode_timedelta=False, consolidated=True) as cf_decoded:
        assert reopened.packed.dtype == cf_decoded.packed.dtype
        np.testing.assert_array_equal(reopened.packed.values, source.packed.values)
    assert not any(coord.encoding for coord in reopened.coords.values())
    assert reopened.encoding == {}

    # Pre-metadata checkpoints (predating marex_datetime_coordinate_dtypes) with timecoord != timedim
    # and an unlisted auxiliary datetime coordinate must decode both datetimes rather than returning raw int64.
    pre_meta_input = extremes.rename({"time": "step"}).assign_coords(valid_time=("step", extremes.time.values)).drop_vars("step")
    pre_meta_tracker = _track_coordinates(
        pre_meta_input,
        wet.any("depth"),
        tmp_path / "pre_meta_trk",
        "persist",
        area_filter_absolute=1,
        dimensions={"time": "step", "y": "lat", "x": "lon"},
        coordinates={"time": "valid_time", "y": "lat", "x": "lon"},
    )
    aux_ns = np.datetime64("2020-05-01T00:00:00", "ns") + nums.astype("timedelta64[h]")
    pre_meta_saved = (
        extremes.rename({"time": "step"})
        .assign_coords(aux_dt=("step", aux_ns))
        .chunk({"step": 2})
        .to_dataset(name="data_bin_preproc")
    )
    pre_meta_saved.step.encoding = {"units": "seconds since 1970-01-01", "dtype": "int64"}
    pre_meta_saved.aux_dt.encoding = {"units": "nanoseconds since 1970-01-01", "dtype": "int64"}
    pre_meta_path = str(tmp_path / "pre_metadata_legacy.zarr")
    write_zarr(pre_meta_saved, pre_meta_path, mode="w", zarr_format=2, consolidated=True)
    reopened_pre_meta = pre_meta_tracker._load_preprocess_checkpoint(pre_meta_path)
    assert reopened_pre_meta.step.dtype == np.dtype("datetime64[s]")
    np.testing.assert_array_equal(reopened_pre_meta.step.values, extremes.time.values)
    assert reopened_pre_meta.aux_dt.dtype == np.dtype("datetime64[ns]")
    np.testing.assert_array_equal(reopened_pre_meta.aux_dt.values, aux_ns)
    assert pre_meta_tracker._datetime_coordinate_dtypes["aux_dt"] == "datetime64[ns]"


def test_timedelta_axis_and_auxiliary_offset_survive_tracking_and_checkpoint(client, tmp_path):
    extremes, wet, _, _ = _coordinate_inputs("ms")
    extremes, wet = extremes.any("depth"), wet.any("depth")
    steps = np.arange(extremes.sizes["time"], dtype=np.int64)
    counts = steps + 16_777_217
    counts[0] = -3
    counts[-1] = np.iinfo(np.int64).min
    extremes = extremes.assign_coords(
        time=(123 + steps * 10_000).view("timedelta64[ms]"),
        offset=("time", da.from_array(counts.view("timedelta64[ns]"), chunks=extremes.chunksizes["time"])),
    )
    packed = {"_FillValue": -3, "dtype": "float32", "scale_factor": 0.1}
    extremes.offset.encoding = packed.copy()
    kwargs = {"area_filter_absolute": 1, "allow_merging": True, "nn_partitioning": False}
    path = tmp_path / "checkpoint"
    tracker = _track_coordinates(extremes, wet, path, "persist", **kwargs)
    saved, _ = tracker.run_preprocess(checkpoint="save")
    fresh = _track_coordinates(extremes.drop_vars("offset"), wet, path, "persist", **kwargs)
    same = tracker.run(return_merges=True, checkpoint="load")
    loaded = fresh.run(return_merges=True, checkpoint="load")
    streamed = _track_coordinates(extremes, wet, tmp_path / "streaming", "streaming", **kwargs).run(return_merges=True)
    try:
        assert isinstance(saved.indexes["time"], pd.TimedeltaIndex)
        assert saved.offset.chunks == extremes.offset.chunks
        np.testing.assert_array_equal(saved.offset.data.compute().view("i8"), counts)
        for events, merges in (same, loaded, streamed):
            assert events.offset.dtype == extremes.offset.dtype
            assert events.offset.chunks == (events.ID_field.chunksizes["time"],)
            assert events.offset.encoding == {}
            np.testing.assert_array_equal(events.offset.data.compute().view("i8"), counts)
            for times in (events.time_start, events.time_end, merges.merge_time):
                assert times.size > 0
                assert times.dtype == extremes.time.dtype
        _identical(same, loaded, "timedelta checkpoints")
        _identical(streamed, loaded, "timedelta streaming")
    finally:
        marEx.clear_staging(streamed[0])
    assert extremes.offset.encoding == packed


@pytest.mark.filterwarnings("error:invalid value encountered in cast:RuntimeWarning")
def test_checkpoint_round_trips_packed_time(client, tmp_path, packed_time_encoding):
    extremes, wet, _, _ = _coordinate_inputs("s")
    times = _second_precision_times()
    times[-1] = np.datetime64("NaT")
    extremes = extremes.any("depth").assign_coords(time=times)
    extremes.time.encoding = packed_time_encoding.copy()
    wet = wet.any("depth")
    kwargs = {"area_filter_absolute": 1, "allow_merging": True, "nn_partitioning": False}

    def round_trip():
        tracker = _track_coordinates(extremes, wet, tmp_path, "persist", **kwargs)
        saved, _ = tracker.run_preprocess(checkpoint="save")
        fresh = _track_coordinates(extremes, wet, tmp_path, "persist", **kwargs)
        loaded, _ = fresh.run_preprocess(checkpoint="load")
        return saved, loaded

    saved, loaded = released(round_trip, "packed time checkpoint")

    xr.testing.assert_identical(loaded.compute(), saved.compute())
    for result in (saved, loaded):
        assert result.time.dtype == times.dtype
        np.testing.assert_array_equal(result.time.values, times)
        assert result.chunks == extremes.chunks
    assert extremes.time.encoding == packed_time_encoding


def _assert_coordinate_types(events, merges, source):
    for name in ("time", "quality", "sensor_depth", "sensor_timestamp", "gregorian_timestamp"):
        actual = events[name]
        expected = source[name]
        assert actual.dtype == expected.dtype, name
        actual_values, expected_values = actual.values, expected.values
        assert type(actual_values[0]) is type(expected_values[0]), name
        np.testing.assert_array_equal(actual_values, expected_values, err_msg=name)

    time_values = source.time.values
    for actual in (events.time_start, events.time_end, merges.merge_time):
        assert actual.size > 0, actual.name
        assert actual.dtype == source.time.dtype, actual.name
        values = actual.values
        assert type(values[0]) is type(time_values[0]), actual.name
        assert np.isin(values, time_values).all(), actual.name


@pytest.mark.parametrize("time_type", ["s", "ms", "ns", "gregorian", "proleptic_gregorian", "360_day"])
@pytest.mark.parametrize("volumetric", [False, True], ids=["gridded", "volumetric"])
def test_coordinate_types_and_values_match_across_storage_routes(client, tmp_path, time_type, volumetric):
    extremes, wet, bounds, areas = _coordinate_inputs(time_type)
    if volumetric:
        kwargs = {
            "dimensions": {"time": "time", "z": "depth", "y": "lat", "x": "lon"},
            "layer_bounds": bounds,
            "cell_areas": areas,
            "volume_filter_absolute": 1.0,
        }
    else:
        extremes = extremes.any("depth")
        wet = wet.any("depth")
        kwargs = {"area_filter_absolute": 1, "allow_merging": True, "nn_partitioning": False}
    extremes = _with_raw_cf_coords(extremes, "time")
    for name in ("quality", "sensor_depth", "sensor_timestamp", "gregorian_timestamp"):
        assert extremes[name].chunks is not None

    persist = _track_coordinates(extremes, wet, tmp_path / "persist", "persist", **kwargs).run(return_merges=True)
    streaming = _track_coordinates(extremes, wet, tmp_path / "streaming", "streaming", **kwargs).run(return_merges=True)
    try:
        for events, merges in (persist, streaming):
            _assert_coordinate_types(events, merges, extremes)
            _assert_raw_cf_coords(events, extremes)
        assert streaming[0].ID_field.chunks == persist[0].ID_field.chunks
        _identical(streaming, persist, time_type)

        path = tmp_path / "exported.zarr"
        streaming[0].to_zarr(path, consolidated=False)
        time_coder = (
            xr.coders.CFDatetimeCoder(use_cftime=True)
            if extremes.time.dtype.kind == "O"
            else xr.coders.CFDatetimeCoder(use_cftime=False, time_unit=time_type)
        )
        decoders = dict.fromkeys(("time", "time_start", "time_end"), time_coder)
        decoders["sensor_timestamp"] = xr.coders.CFDatetimeCoder(time_unit=np.datetime_data(extremes.sensor_timestamp.dtype)[0])
        decoders["gregorian_timestamp"] = xr.coders.CFDatetimeCoder(use_cftime=True)
        decoders.update(dict.fromkeys(_RAW_COORDS, False))
        with xr.open_zarr(path, decode_times=decoders, decode_timedelta=False, mask_and_scale=False, consolidated=False) as saved:
            for name in ("time", "quality", "sensor_depth", "sensor_timestamp", "gregorian_timestamp", *_RAW_COORDS):
                np.testing.assert_array_equal(saved[name].values, extremes[name].values, err_msg=name)
            for name in _RAW_COORDS:
                assert saved[name].dtype == extremes[name].dtype
    finally:
        marEx.clear_staging(streaming[0])


@pytest.mark.parametrize("calendar", ["datetime64", "360_day"])
def test_unstructured_private_stores_preserve_coordinates(client, tmp_path, calendar):
    ntime, rows, cols = 7, 2, 6
    pattern = np.zeros((ntime, rows, cols), dtype=bool)
    pattern[:, 0, [1, 4]] = True
    pattern[2:4, 0, 2:4] = True
    source, wet, neighbours, areas = tracker_inputs(pattern, rows, cols, time_chunk=2)
    step = np.arange(ntime)
    axis = (
        np.datetime64("2500-01-01", "s") + step.astype("timedelta64[D]")
        if calendar == "datetime64"
        else xr.date_range("2001-02-27", periods=ntime, calendar=calendar, use_cftime=True)
    )
    cells = source.sizes["ncells"]
    months = np.datetime64("1999-01", "M") + np.arange(ntime * cells).reshape(ntime, cells).astype("timedelta64[M]")
    gregorian = xr.date_range("2001-02-27", periods=ntime, calendar="gregorian", use_cftime=True)
    millis = np.datetime64("2000-01-01T00:00:00.123", "ms") + step.astype("timedelta64[D]")
    source = (
        source.rename(time="step")
        .drop_vars("step")
        .assign_coords(
            valid_time=("step", np.asarray(axis)),
            temp=("step", step),
            millis=("step", millis),
            gregorian=("step", gregorian.values),
            month=(("step", "ncells"), da.from_array(months, chunks=(2, cells))),
            cell_month=("ncells", da.from_array(months[0], chunks=cells)),
        )
    )
    source = _with_raw_cf_coords(source, "step")
    kwargs = {
        "unstructured_grid": True,
        "regional_mode": False,
        "neighbours": neighbours,
        "cell_areas": areas,
        "dimensions": {"time": "step", "x": "ncells"},
        "coordinates": {"time": "valid_time", "x": "lon", "y": "lat"},
        "area_filter_absolute": 1,
        "allow_merging": True,
        "nn_partitioning": False,
    }

    with warnings.catch_warnings():
        zarr_warning = getattr(zarr.errors, "ZarrUserWarning", None)
        if zarr_warning is not None:
            warnings.simplefilter("error", zarr_warning)
        baseline = _track_coordinates(source, wet, tmp_path / "persist", "persist", **kwargs).run(return_merges=True)
        streamed = _track_coordinates(source, wet, tmp_path / "streaming", "streaming", **kwargs).run(return_merges=True)
        try:
            for events, merges in (baseline, streamed):
                _assert_raw_cf_coords(events, source)
                assert events.ID_field.chunks == baseline[0].ID_field.chunks
                assert events.month.chunks == events.ID_field.chunks
                assert events.cell_month.chunks == (source.chunksizes["ncells"],)
                for name in ("valid_time", "millis", "gregorian", "month", "cell_month", "temp", *_RAW_COORDS):
                    actual, expected = events[name], source[name]
                    assert actual.dtype == expected.dtype, name
                    assert actual.encoding == {}, name
                    np.testing.assert_array_equal(actual.values, expected.values, err_msg=name)
                    assert type(actual.values.flat[0]) is type(expected.values.flat[0])
                assert merges.merge_time.size > 0
                assert merges.merge_time.dtype == source.valid_time.dtype
                assert np.isin(merges.merge_time.values, source.valid_time.values).all()
                _identical((events, merges), baseline, calendar)

            exported = tmp_path / "events.zarr"
            # Older xarray needs eager monthly dates for its public CF encoder.
            output = streamed[0].compute()
            output.to_zarr(exported, consolidated=False)
            time_coder = xr.coders.CFDatetimeCoder(use_cftime=calendar == "360_day", time_unit="s")
            decoders = dict.fromkeys(_RAW_COORDS, False)
            decoders.update(dict.fromkeys(("step", "valid_time", "time_start", "time_end"), time_coder))
            decoders["millis"] = xr.coders.CFDatetimeCoder(time_unit="ms")
            decoders["gregorian"] = xr.coders.CFDatetimeCoder(use_cftime=True)
            with xr.open_zarr(
                exported, decode_times=decoders, decode_timedelta=False, mask_and_scale=False, consolidated=False
            ) as reopened:
                for name in ("valid_time", "millis", "gregorian", "month", "cell_month", "temp", *_RAW_COORDS):
                    np.testing.assert_array_equal(reopened[name].values, output[name].values, err_msg=name)

            if calendar == "datetime64":
                path = tmp_path / "checkpoint"
                tracker = _track_coordinates(source, wet, path, "persist", **kwargs)
                saved, _ = tracker.run_preprocess(checkpoint="save")
                fresh = _track_coordinates(source.drop_vars("month"), wet, path, "persist", **kwargs)
                for loader in (tracker, fresh):
                    loaded, _ = loader.run_preprocess(checkpoint="load")
                    assert loaded.step.dtype == source.valid_time.dtype
                    assert loaded.month.dtype == source.month.dtype
                    assert loaded.month.chunks == loaded.chunks == source.chunks
                    assert loaded.month.encoding == {}
                    _assert_raw_cf_coords(loaded, source)
                    xr.testing.assert_identical(loaded.compute(), saved.compute())
        finally:
            marEx.clear_staging(streamed[0])


@pytest.mark.parametrize("mode", ["persist", "streaming"])
@pytest.mark.parametrize("time_type", ["ms", "gregorian"])
def test_checkpoint_restores_datetime_coordinates_on_same_and_fresh_tracker(client, tmp_path, mode, time_type):
    extremes, wet, _, _ = _coordinate_inputs(time_type)
    extremes = extremes.any("depth")
    wet = wet.any("depth")
    kwargs = {"area_filter_absolute": 1, "allow_merging": True, "nn_partitioning": False}
    tracker = _track_coordinates(extremes, wet, tmp_path, mode, **kwargs)
    saved, _ = tracker.run_preprocess(checkpoint="save")
    assert saved.time.dtype == extremes.time.dtype
    assert tracker.data_bin is None

    # The checkpoint must supply its own specification, even when the constructor's axis has a different type.
    ns_times = np.datetime64("2001-02-27", "ns") + np.arange(extremes.sizes["time"]).astype("timedelta64[D]")
    fresh = _track_coordinates(extremes.assign_coords(time=ns_times), wet, tmp_path, mode, **kwargs)
    same_result = tracker.run(return_merges=True, checkpoint="load")
    fresh_result = fresh.run(return_merges=True, checkpoint="load")
    try:
        for events, merges in (same_result, fresh_result):
            _assert_coordinate_types(events, merges, extremes)
        _identical(same_result, fresh_result, time_type)
    finally:
        if mode == "streaming":
            marEx.clear_staging(same_result[0])
            marEx.clear_staging(fresh_result[0])


@pytest.mark.parametrize("volumetric", [False, True], ids=["gridded", "volumetric"])
def test_streaming_preserves_relabeled_time_chunks_and_object_string_coords(client, tmp_path, volumetric):
    extremes, wet, bounds, areas = _coordinate_inputs("ns")
    steps = np.arange(extremes.sizes["time"])
    tags = np.array([f"obs-{i}" for i in steps], dtype=object)
    coarse_dates = np.datetime64("2001-02-27", "D") + steps.astype("timedelta64[D]")
    extremes = extremes.assign_coords(tag=("time", tags), obs_day=("time", coarse_dates)).chunk({"time": 2})
    if volumetric:
        kwargs = {
            "dimensions": {"time": "time", "z": "depth", "y": "lat", "x": "lon"},
            "layer_bounds": bounds,
            "cell_areas": areas,
            "volume_filter_absolute": 1.0,
        }
    else:
        extremes = extremes.any("depth")
        wet = wet.any("depth")
        kwargs = {"area_filter_absolute": 1, "allow_merging": True, "nn_partitioning": False}

    def run():
        p_ev, p_mg = _track_coordinates(extremes, wet, tmp_path / "p", "persist", **kwargs).run(return_merges=True)
        persist = (p_ev.compute(), p_mg.compute())
        del p_ev, p_mg
        s_ev, s_mg = _track_coordinates(extremes, wet, tmp_path / "s", "streaming", **kwargs).run(return_merges=True)
        staging_dir = s_ev.encoding["marex_staging_dir"]
        try:
            relabeled = zarr.open_group(f"{staging_dir}/relabeled_id_field.zarr", mode="r")["relabeled_id_field"]
            chunk0 = relabeled.chunks[0]
            stream = (s_ev.compute(), s_mg.compute())
            del s_ev, s_mg
            return persist, stream, chunk0
        finally:
            marEx.clear_staging(staging_dir)

    persist, stream, chunk0 = released(run, "relabeled chunks and object coords")
    assert chunk0 == 2
    _identical(stream, persist, "object-and-coarse-coords")
    np.testing.assert_array_equal(stream[0]["tag"].values, tags)
    assert stream[0]["obs_day"].dtype == extremes["obs_day"].dtype
    np.testing.assert_array_equal(stream[0]["obs_day"].values, extremes["obs_day"].values)
