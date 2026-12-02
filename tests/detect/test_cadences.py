"""Clock slot mapping for sub-daily seasonal cycles."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from marEx.core.time_axis import infer_cycle


@pytest.mark.parametrize("freq,steps_per_day", [("16min", 90), ("1h", 24), ("6h", 4)])
@pytest.mark.parametrize("offset", ["0s", "0.125s"])
def test_subdaily_clock_slots_cover_each_phase(freq, steps_per_day, offset):
    dates = pd.date_range("2000-01-01", periods=2 * steps_per_day, freq=freq) + pd.Timedelta(offset)
    time = xr.DataArray(dates, dims="time")
    cycle = infer_cycle(time)
    assert cycle.steps_per_day == steps_per_day
    expected = np.arange(1, dates.size + 1)
    np.testing.assert_array_equal(cycle.index_of(time), expected)

    missing = dates.values.copy()
    missing[1] = np.datetime64("NaT")
    expected = expected.astype(np.float64)
    expected[1] = np.nan
    np.testing.assert_array_equal(cycle.index_of(time.copy(data=missing)), expected)
