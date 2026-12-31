"""
MarEx Track: Coordinate unification and unstructured-grid setup.

Stateless helpers for coordinate-system handling and unstructured-grid
preparation, extracted from the tracker orchestrator. Functions that mutated
tracker state (auto-detecting ``coordinate_units``, converting coordinates to
degrees, building the sparse dilation matrix, dropping coordinate variables)
return the values they produced so the orchestrator can reassign them.
Behaviour and numerics are identical to the original ``tracker`` methods.
"""

from typing import Optional, Tuple

import numpy as np
import xarray as xr
from scipy.sparse import coo_matrix, csr_matrix, eye

from .._dependencies import warn_missing_dependency
from ..exceptions import ConfigurationError, create_coordinate_error, create_data_validation_error
from ..logging_config import get_logger

logger = get_logger(__name__)

try:
    import jax.numpy as jnp
except ImportError:
    jnp = np  # type: ignore[misc]  # Alias for jnp when JAX not available
    warn_missing_dependency("jax", "Some functionality")


def unify_coordinates(
    data_bin: xr.DataArray,
    regional_mode: bool,
    coordinate_units: Optional[str],
    xcoord: str,
    ycoord: str,
    unstructured_grid: bool = False,
) -> Tuple[Optional[str], xr.DataArray]:
    """Unify the coordinate system to degrees.

    Returns ``(coordinate_units, data_bin)`` with units auto-detected (if not
    provided for global data) and radian coordinates converted to degrees.
    """
    if regional_mode:
        if coordinate_units is None:
            raise create_coordinate_error(
                "coordinate_units must be specified when regional_mode=True",
                suggestions=[
                    "Set coordinate_units='degrees' for degree-based coordinates",
                    "Set coordinate_units='radians' for radian-based coordinates",
                ],
            )
        if coordinate_units not in ["degrees", "radians"]:
            raise create_coordinate_error(
                f"Invalid coordinate_units '{coordinate_units}'",
                details="coordinate_units must be either 'degrees' or 'radians'",
                suggestions=["Use coordinate_units='degrees' or coordinate_units='radians'"],
            )
    else:
        # Check if coordinate_units is explicitly specified
        if coordinate_units is not None:
            if coordinate_units not in ["degrees", "radians"]:
                raise create_coordinate_error(
                    f"Invalid coordinate_units '{coordinate_units}'",
                    details="coordinate_units must be either 'degrees' or 'radians'",
                    suggestions=["Use coordinate_units='degrees' or coordinate_units='radians'"],
                )
            # Use explicitly specified coordinate units
        else:
            # Auto-detect coordinate units for global data
            lon = data_bin[xcoord]
            lon_range = float(lon.max()) - float(lon.min())
            # Global grids come in two conventions: endpoint-exclusive (e.g. 0 to 360-dlon,
            # so the range is one grid step short of a full turn) and endpoint-inclusive
            # (the range is exactly a full turn). Accept either, with a half-step tolerance.
            #
            # Matching only "close to a full turn" with a +-1.5*dlon window is unbounded: on a
            # short-range grid with few points dlon grows large enough to swallow unrelated
            # ranges, and a 10 degree grid with 5 points was mis-detected as radians because
            # |10 - 2*pi| = 3.72 fell inside a 3.75 tolerance. Matching only the
            # endpoint-exclusive span is the opposite error: it rejects genuine full-turn
            # grids whose range is exactly 360 (or 2*pi).
            dlon = lon_range / max(int(lon.size) - 1, 1)
            if lon.ndim == 2:
                lon_values = np.asarray(lon.values, dtype=np.float64)
                # The longitude direction may be along either axis on a structured grid.
                # Repeated rows or columns contribute no longitude step.
                dlon = 0.0
                for axis in (0, 1):
                    steps = np.abs(np.diff(lon_values, axis=axis))
                    steps = steps[np.isfinite(steps) & (steps > 0)]
                    if steps.size:
                        dlon = max(dlon, float(np.median(steps)))

            # Check for degrees (range close to 360, or to 360 - dlon)
            if min(abs(lon_range - 360.0), abs(lon_range - (360.0 - dlon))) <= max(1.0, 0.5 * dlon):
                coordinate_units = "degrees"

            # Check for radians (range close to 2π, or to 2π - dlon)
            elif min(abs(lon_range - 2 * np.pi), abs(lon_range - (2 * np.pi - dlon))) <= max(0.02, 0.5 * dlon):
                coordinate_units = "radians"

            # If neither, throw error
            else:
                # regional_mode is not implemented for unstructured grids, so it is only
                # offered on a structured one; coordinate_units alone works on both.
                regional_suggestion = (
                    [] if unstructured_grid else ["Use regional_mode=True with coordinate_units specified for regional data"]
                )
                raise create_coordinate_error(
                    f"Cannot auto-detect coordinate units from range {lon_range:.3f}",
                    details=(f"Expected ranges: ~360 degrees or ~{2 * np.pi:.3f} radians. Found range: {lon_range:.3f}"),
                    suggestions=[
                        *regional_suggestion,
                        "Specify coordinate_units='degrees' or coordinate_units='radians' explicitly",
                        "Check that your coordinate values are correct",
                        "Verify x-dimension coordinate ranges",
                    ],
                    context={"detected_range": lon_range, "xdim": xcoord},
                )

    if coordinate_units == "radians":
        data_bin = coordinates_to_degrees(data_bin, xcoord, ycoord)

    return coordinate_units, data_bin


def _coord_rad_to_deg(coord: xr.DataArray) -> xr.DataArray:
    out_dtype = coord.dtype if np.issubdtype(coord.dtype, np.floating) else np.float64
    return np.rad2deg(coord.astype(np.float64)).astype(out_dtype)


def coordinates_to_degrees(data: xr.DataArray, xcoord: str, ycoord: str) -> xr.DataArray:
    """Convert the given radian coordinates on a copy, leaving unlabelled axes alone."""
    return data.assign_coords({name: _coord_rad_to_deg(data[name]) for name in (xcoord, ycoord) if name in data.coords})


def align_structured_grid(
    field: xr.DataArray,
    data: xr.DataArray,
    axes: Tuple[Tuple[str, str], Tuple[str, str]],
    name: str,
) -> xr.DataArray:
    """Match a mask or area field to the input grid before changing its coordinate units."""
    from .volumetric.config import align_to_data

    spatial_dims = tuple(dim for dim, _ in axes)
    for dim in spatial_dims:
        if dim in field.dims and field.sizes[dim] != data.sizes[dim]:
            raise create_data_validation_error(
                f"The {name} has {field.sizes[dim]} cells along '{dim}' but the data has {data.sizes[dim]}",
                suggestions=[f"Build the {name} on the same grid as the extremes field"],
            )
    columns = None
    if any(coord in field.coords and field[coord].ndim == 2 for _, coord in axes):
        columns = xr.DataArray(np.ones(tuple(data.sizes[dim] for dim in spatial_dims), dtype=bool), dims=spatial_dims)
    field = align_to_data(field, data, axes, name, wet_columns=columns)
    # Snap accepted round-off differences to the input labels for exact xarray alignment.
    return field.assign_coords(
        {
            coord: data[coord].variable
            for dim, geographic_coord in axes
            for coord in (dim, geographic_coord)
            if coord in field.coords and coord in data.coords and field[coord].dims == data[coord].dims
        }
    )


def remap_coordinates(
    events_ds: xr.Dataset,
    lat_init: xr.DataArray,
    lon_init: xr.DataArray,
    coordinate_units: Optional[str],
    xcoord: str,
    ycoord: str,
    *,
    wrap_centroid_longitude: bool = True,
) -> xr.Dataset:
    """Remap coordinates to original lat/lon values after processing.
    Return centroids in the input units and longitude range.
    """
    # Re-assign original coordinates from original marEx input
    lat_var = lat_init.variable.compute()
    lon_var = lon_init.variable.compute()
    events_ds = events_ds.assign_coords({ycoord: lat_var, xcoord: lon_var})

    if "centroid" in events_ds.data_vars:
        # Remap centroids to original coordinate system
        # (lat, lon) currently in degrees [-90,90], [-180,180]
        # Not persisted: the centroid is already anchored by the tracker (in cluster memory, or
        # on disk under streaming), and the remap is fused into a single blockwise kernel.
        centroids = events_ds["centroid"]
        attrs = dict(centroids.attrs)
        lon_vals = np.asarray(lon_var.values)
        finite_lons = lon_vals[np.isfinite(lon_vals)] if wrap_centroid_longitude else None
        if finite_lons is not None and finite_lons.size:
            import dask.array as da
            from dask.base import is_dask_collection

            lon_min_raw = float(finite_lons.min())
            lon_max_raw = float(finite_lons.max())
            # Compare at the coarser precision of the grid and stored centroids so
            # float32-rounded endpoints on a float64 inclusive grid stay in range.
            lon_float_dtype = np.result_type(lon_var.dtype, np.float32)
            centroid_float_dtype = np.result_type(centroids.dtype, np.float32)
            compare_dtype = np.float32 if np.float32 in (lon_float_dtype, centroid_float_dtype) else np.float64
            if coordinate_units == "radians":
                lon_min, lon_max = np.rad2deg([lon_min_raw, lon_max_raw])
                abs_endpoints = np.abs(np.asarray([lon_min_raw, lon_max_raw], dtype=lon_float_dtype))
                abs_endpoints64 = np.abs(np.asarray([lon_min_raw, lon_max_raw], dtype=np.float64))
                rad_mid_ulp = 0.25 * float(
                    np.rad2deg(np.spacing(abs_endpoints)).sum() + np.rad2deg(np.spacing(abs_endpoints64)).sum()
                )
            else:
                lon_min, lon_max = lon_min_raw, lon_max_raw
                rad_mid_ulp = 0.0

            # In the gap between the last and first centres, keep the conventional
            # branch when possible. A float32 pi can lie just outside that branch.
            tol = 360.0e-6
            if lon_min >= -180.0 - tol and lon_max <= 180.0 + tol:
                lower, upper = -180.0, 180.0
            elif lon_min >= -tol and lon_max <= 360.0 + tol:
                lower, upper = 0.0, 360.0
            else:
                raw_lower = 0.5 * (lon_min + lon_max - 360.0)
                eff_ulp = rad_mid_ulp
                if lon_vals.ndim == 1 and 3 <= finite_lons.size <= 65536:
                    sorted_deg = finite_lons.astype(np.float64)
                    if coordinate_units == "radians":
                        sorted_deg = np.rad2deg(sorted_deg)
                    sorted_deg.sort()
                    diffs = np.diff(sorted_deg)
                    mean_step = (sorted_deg[-1] - sorted_deg[0]) / (finite_lons.size - 1)
                    # On a complete regular grid, averaging the centres reduces radian rounding error.
                    if (
                        mean_step > 0.0
                        and np.max(np.abs(diffs - mean_step)) <= max(1e-3 * mean_step, 1e-4)
                        and abs(finite_lons.size * mean_step - 360.0) <= 1e-2
                    ):
                        raw_lower = float(sorted_deg.mean()) - 180.0
                        eff_ulp = 2.5 * rad_mid_ulp / np.sqrt(finite_lons.size)
                # Preserve the width of the branch and keep centroids one ULP below the upper edge inside.
                raw_upper = raw_lower + 360.0
                upper_cap = 0.5 * float(np.spacing(compare_dtype(abs(raw_upper))))
                shift = min(eff_ulp, upper_cap)
                lower = raw_lower - shift
                upper = lower + 360.0

            comp_axis = centroids.get_axis_num("component")
            to_radians = coordinate_units == "radians"
            out_dtype = np.deg2rad(np.empty(0, dtype=centroids.dtype)).dtype if to_radians else centroids.dtype
            min_cmp, max_cmp = compare_dtype(lon_min), compare_dtype(lon_max)
            min_rad_cmp, max_rad_cmp = compare_dtype(lon_min_raw), compare_dtype(lon_max_raw)

            def _remap_block(block: np.ndarray) -> np.ndarray:
                idx = [slice(None)] * block.ndim
                idx[comp_axis] = 1
                lon_idx = tuple(idx)
                c_lon = block[lon_idx]
                deg_lon = c_lon.astype(compare_dtype, copy=False)
                inside = (deg_lon >= min_cmp) & (deg_lon <= max_cmp)
                if to_radians:
                    rad_lon = np.deg2rad(deg_lon)
                    inside |= (rad_lon >= min_rad_cmp) & (rad_lon <= max_rad_cmp)
                # Choose whole turns in degrees before converting units. Compare directly
                # against [lower, upper) so subtracting a wider-exponent lower cannot round
                # 1 ULP below upper into the next turn, keep inclusive endpoints, and preserve -0.0.
                lon64 = c_lon.astype(np.float64, copy=False)
                finite_c = np.isfinite(lon64)
                safe_lon = np.where(finite_c, lon64, lower)
                in_branch = finite_c & (safe_lon >= lower) & (safe_lon < upper)
                turns = np.floor((safe_lon - lower) / 360.0)
                turns = np.where(finite_c & (safe_lon >= upper) & (turns == 0), 1.0, turns)
                turns = np.where(finite_c & (~in_branch) & (safe_lon - 360.0 * turns < lower), turns - 1.0, turns)
                keep_orig = inside | in_branch | (turns == 0)
                shifted = (safe_lon - 360.0 * turns).astype(c_lon.dtype)
                shifted = np.where(
                    (~keep_orig) & (shifted.astype(np.float64) >= upper),
                    (shifted.astype(np.float64) - 360.0).astype(c_lon.dtype),
                    shifted,
                )
                wrapped_lon = np.where(~finite_c, np.nan, np.where(keep_orig, c_lon, shifted)).astype(c_lon.dtype, copy=False)
                out = block.copy()
                out[lon_idx] = wrapped_lon
                return np.deg2rad(out) if to_radians else out

            if is_dask_collection(centroids.data):
                data = centroids.data
                if len(data.chunks[comp_axis]) > 1:
                    data = data.rechunk({comp_axis: -1})
                mapped = da.map_blocks(_remap_block, data, dtype=out_dtype, meta=np.empty((0,) * data.ndim, dtype=out_dtype))
                centroids = centroids.copy(data=mapped)
            else:
                centroids = centroids.copy(data=_remap_block(np.asarray(centroids.data)))
        elif coordinate_units == "radians":
            centroids = np.deg2rad(centroids)
        # The legacy degree output has no units attribute. Preserve its metadata contract
        # while retaining declared units and recording any conversion to radians.
        if coordinate_units is not None and (coordinate_units == "radians" or "units" in attrs):
            attrs["units"] = coordinate_units
        events_ds["centroid"] = centroids.assign_attrs(attrs)

    return events_ds


def setup_unstructured_grid(
    temp_dir: str,
    neighbours: xr.DataArray,
    cell_areas: xr.DataArray,
    max_iteration: int,
    data_bin: xr.DataArray,
    mask: xr.DataArray,
    lat: xr.DataArray,
    lon: xr.DataArray,
    xdim: str,
    xcoord: str,
    ycoord: str,
) -> Tuple[str, xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, int, xr.DataArray, csr_matrix]:
    """Set up special handling for unstructured grids.

    Returns ``(scratch_dir, data_bin, mask, lat, lon, max_iteration,
    neighbours_int, dilate_sparse)``.
    """
    if not temp_dir:
        raise ConfigurationError(
            "Missing temporary directory for unstructured processing",
            details="Unstructured grids require temporary storage for memory efficiency",
            suggestions=[
                "Provide temp_dir parameter: tracker(..., temp_dir='/tmp/marex')",
                "Ensure directory has sufficient space and write permissions",
            ],
        )

    scratch_dir = temp_dir

    # Remove coordinate variables to avoid memory issues
    data_bin = data_bin.drop_vars({ycoord, xcoord})
    mask = mask.drop_vars({ycoord, xcoord})
    lat = lat.drop_vars(lat.coords)
    lon = lon.drop_vars(lon.coords)
    neighbours = neighbours.drop_vars({ycoord, xcoord, "nv"}.intersection(set(neighbours.coords)))

    # Spatial chunking of neighbours/cell_areas is validated by the caller, which needs the
    # rechunked cell_areas before this point.

    # Initialise dilation array for unstructured grid
    neighbours_int = neighbours.astype(np.int32) - 1  # Convert to 0-based indexing

    # Validate neighbour array structure
    if neighbours_int.shape[0] != 3:
        raise create_data_validation_error(
            "Invalid neighbour array for triangular grid",
            details=f"Expected shape (3, ncells), got {neighbours_int.shape}",
            suggestions=[
                "Ensure triangular grid connectivity",
                "Check neighbour array from grid file",
                "Verify unstructured grid format",
            ],
            data_info={
                "actual_shape": neighbours_int.shape,
                "expected_shape": "(3, ncells)",
            },
        )
    if neighbours_int.dims != ("nv", xdim):
        raise create_data_validation_error(
            "Invalid neighbour array dimensions",
            details=f"Expected dimensions ('nv', '{xdim}'), got {neighbours_int.dims}",
            suggestions=[
                "Check dimension names in grid file",
                "Verify coordinate mapping",
            ],
            data_info={
                "actual_dims": neighbours_int.dims,
                "expected_dims": ("nv", xdim),
            },
        )

    # Construct sparse dilation matrix
    dilate_sparse = build_sparse_dilation_matrix(neighbours_int)

    return scratch_dir, data_bin, mask, lat, lon, max_iteration, neighbours_int, dilate_sparse


def build_sparse_dilation_matrix(neighbours_int: xr.DataArray) -> csr_matrix:
    """Build sparse matrix for efficient dilation operations on unstructured grid."""
    # Create row and column indices for sparse matrix
    row_indices = jnp.repeat(jnp.arange(neighbours_int.shape[1]), 3)
    col_indices = neighbours_int.data.compute().T.flatten()

    # Filter out negative values (invalid connections)
    valid_mask = col_indices >= 0
    row_indices = row_indices[valid_mask]
    col_indices = col_indices[valid_mask]

    # Create the sparse matrix for dilation
    ncells = neighbours_int.shape[1]
    dilate_coo = coo_matrix(
        (jnp.ones_like(row_indices, dtype=bool), (row_indices, col_indices)),
        shape=(ncells, ncells),
    )
    dilate_sparse = csr_matrix(dilate_coo)

    # Add identity matrix to include self-connections
    identity = eye(neighbours_int.shape[1], dtype=bool, format="csr")
    dilate_sparse = dilate_sparse + identity

    logger.info("Finished constructing the sparse dilation matrix")

    return dilate_sparse
