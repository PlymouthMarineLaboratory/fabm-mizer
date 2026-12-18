#!/usr/bin/env python3
"""
Updating gather_forcing.py to use xarray with support from Claude Opus 5.5

Plankton-biomass-weighted vertical means from NEMO-ERSEM AMM7 daily output.

For every day and water column:

    B        = P1_c + P2_c + P3_c + P4_c + Z4_c + Z5_c + Z6_c
    bm_int   = sum_z( B    * e3t )                    depth-integrated plankton carbon
    bm2_int  = sum_z( B**2 * e3t )
    X (out)  = sum_z( B * e3t * X ) / bm_int          for each plankton variable X and votemper

i.e. the depth each group/temperature is "seen" at by the average unit of plankton carbon.

Expected input layout:  <source>/<YYYY>/<MM>/amm7_1d_*_ptrc_T.nc   (plankton carbon + e3t)
                        <source>/<YYYY>/<MM>/amm7_1d_*_grid_T.nc   (votemper)

Example:
    python gather_forcing.py /nerc/n01/n01/momme/AMM7-HINDCAST-v0 out.nc --start 2000 --stop 2003
"""

import argparse
import datetime
import glob
import os
import sys

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

PTRC_PATTERN = 'AMM7_CNRM-ESM2_ssp370_1d_*.org_T.nc' #'AMM7_1d_*_ptrc_T.nc'
GRID_PATTERN = 'AMM7_CNRM-ESM2_ssp370_1d_????????_????????.grid_T.nc' #'AMM7_1d_*_grid_T.nc'
VARIABLES = ['P1_c', 'P2_c', 'P3_c', 'P4_c', 'Z4_c', 'Z5_c', 'Z6_c']
TEMPERATURE = 'votemper'
THICKNESS = 'e3t'
TIME = 'time_counter'
HORIZONTAL_COORDS = ['nav_lat', 'nav_lon']
FILL_VALUE = np.float32(1e20)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='directory of NEMO-ERSEM output, containing YYYY/MM subdirectories')
    parser.add_argument('target', help='output NetCDF file')
    parser.add_argument('--start', type=int, help='first year (default: earliest year directory in source)')
    parser.add_argument('--stop', type=int, help='last year, inclusive (default: latest year directory in source)')
    parser.add_argument('--time-chunk', type=int, default=1,
                        help='days processed per dask chunk; larger is faster but uses more memory (default: 1)')
    parser.add_argument('--compress', action='store_true', help='zlib-compress the output variables')
    parser.add_argument('--overwrite', action='store_true', help='replace target if it already exists')
    args = parser.parse_args()

    if not os.path.isdir(args.source):
        parser.error(f'source must be a directory ({args.source} is not)')
    if os.path.exists(args.target) and not args.overwrite:
        parser.error(f'{args.target} already exists; pass --overwrite to replace it')

    if args.start is None or args.stop is None:
        first, last = find_year_range(args.source)
        if args.start is None:
            args.start = first
            print(f'Start year: {args.start:04d}')
        if args.stop is None:
            args.stop = last
            print(f'Stop year: {args.stop:04d}')
    if args.start > args.stop:
        parser.error(f'--start ({args.start}) is after --stop ({args.stop})')
    return args


def find_year_range(source):
    """Earliest and latest YYYY subdirectory of source."""
    years = [int(os.path.basename(path))
             for path in glob.glob(os.path.join(source, '[0-9][0-9][0-9][0-9]'))
             if os.path.isdir(path)]
    if not years:
        sys.exit(f'No YYYY year directories found in {source}')
    return min(years), max(years)


def find_one(directory, pattern):
    paths = glob.glob(os.path.join(directory, pattern))
    if len(paths) != 1:
        sys.exit(f'Expected exactly one file matching {pattern} in {directory}, found {len(paths)}: {paths}')
    return paths[0]


def monthly_files(source, start, stop):
    """Lists of ptrc_T and grid_T paths, one per month, in time order."""
    ptrc_paths, grid_paths = [], []
    for year in range(start, stop + 1):
        for month in range(1, 13):
            directory = os.path.join(source, f'{year:04d}', f'{month:02d}')
            ptrc_paths.append(find_one(directory, PTRC_PATTERN))
            grid_paths.append(find_one(directory, GRID_PATTERN))
    return ptrc_paths, grid_paths


def open_series(paths, names, time_chunk):
    """Open the monthly files as one lazily loaded dataset holding only `names` (plus dimension coordinates)."""

    def preprocess(ds):
        missing = [name for name in names if name not in ds.variables]
        if missing:
            raise KeyError(f'{", ".join(missing)} not found in {ds.encoding.get("source")}. '
                           f'Available: {", ".join(ds.variables)}')
        ds = ds[names]
        # Drop auxiliary coordinates we don't use (time_centered, bounds, ...).
        ds = ds.drop_vars([c for c in ds.coords if c not in names and c not in ds.dims])
        return ds.set_coords([c for c in HORIZONTAL_COORDS if c in ds])

    return xr.open_mfdataset(
        paths, preprocess=preprocess,
        combine='nested', concat_dim=TIME,
        data_vars='minimal', coords='minimal', compat='override',  # take nav_lat/nav_lon from the first file
        chunks={TIME: time_chunk},
    )


def check_daily_coverage(time, start, stop):
    """Every day from start-01-01 to stop-12-31 must be present exactly once, in order (calendar-aware)."""
    time = time.load()
    index = time.to_index()
    if not index.is_monotonic_increasing or not index.is_unique:
        sys.exit('time_counter is not strictly increasing: check for misplaced or duplicate files')

    year_month = (time.dt.year * 100 + time.dt.month).values
    days_in_month = time.dt.days_in_month.values  # respects the file's calendar (gregorian, noleap, 360_day, ...)
    problems = []
    for year in range(start, stop + 1):
        for month in range(1, 13):
            present = year_month == year * 100 + month
            count = int(present.sum())
            if count == 0:
                problems.append(f'{year:04d}-{month:02d}: no time steps')
            elif count != days_in_month[present][0]:
                problems.append(f'{year:04d}-{month:02d}: {count} time steps (expected {days_in_month[present][0]})')
    outside = ~np.isin(year_month // 100, np.arange(start, stop + 1))
    if outside.any():
        problems.append(f'{int(outside.sum())} time steps fall outside {start}-{stop}')
    if problems:
        sys.exit('Daily output is incomplete or misplaced:\n  ' + '\n  '.join(problems))


def copy_attrs(source, **extra):
    attrs = {key: source.attrs[key] for key in ('units', 'long_name') if key in source.attrs}
    attrs.update(extra)
    return attrs


def compute_weighted_means(ptrc, temperature):
    e3t = temperature[THICKNESS]
    zdim = next(dim for dim in e3t.dims if dim not in (TIME, 'y', 'x'))

    biomass = sum(ptrc[name] for name in VARIABLES)
    weights = biomass * e3t
    bm_int = weights.sum(zdim, min_count=1)
    bm2_int = (biomass ** 2 * e3t).sum(zdim, min_count=1)
    weights = weights / bm_int.where(bm_int != 0)  # columns without plankton (land) become NaN

    cell_methods = f'{zdim}: mean (weighted by total plankton carbon x cell thickness)'
    out = xr.Dataset()
    for name in VARIABLES:
        out[name] = (weights * ptrc[name]).sum(zdim, min_count=1)
        out[name].attrs = copy_attrs(ptrc[name], cell_methods=cell_methods)
    out[TEMPERATURE] = (weights * temperature[TEMPERATURE]).sum(zdim, min_count=1)
    out[TEMPERATURE].attrs = copy_attrs(temperature[TEMPERATURE], cell_methods=cell_methods)

    biomass_units = ptrc[VARIABLES[0]].attrs.get('units', '?')
    thickness_units = e3t.attrs.get('units', 'm')
    out['bm_int'] = bm_int
    out['bm_int'].attrs = {
        'long_name': f'depth-integrated plankton carbon ({" + ".join(VARIABLES)})',
        'units': f'({biomass_units}) {thickness_units}',
    }
    out['bm2_int'] = bm2_int
    out['bm2_int'].attrs = {
        'long_name': 'depth integral of squared plankton carbon',
        'units': f'({biomass_units})2 {thickness_units}',
    }
    return out


def main():
    args = parse_args()

    ptrc_paths, grid_paths = monthly_files(args.source, args.start, args.stop)
    print(f'Opening {len(ptrc_paths)} months of output...')
    ptrc = open_series(ptrc_paths, VARIABLES + HORIZONTAL_COORDS, args.time_chunk)
    temperature = open_series(grid_paths, [TEMPERATURE] + [THICKNESS], args.time_chunk)
    temperature = temperature.drop_vars([c for c in HORIZONTAL_COORDS if c in temperature.coords])

    check_daily_coverage(ptrc[TIME], args.start, args.stop)
    # Both files must share exactly the same time steps and depth levels.
    try:
        xr.align(ptrc, temperature, join='exact')
    except ValueError as error:
        sys.exit(f'ptrc_T and grid_T files do not match: {error}')
    print(f'Time count: {ptrc.sizes[TIME]}')

    out = compute_weighted_means(ptrc, temperature)
    out[TIME].encoding.update({key: value for key, value in ptrc[TIME].encoding.items()
                               if key in ('units', 'calendar', 'dtype')})
    for store in (out[TIME].attrs, out[TIME].encoding):
        store.pop('bounds', None)  # time_counter_bounds is not copied, so don't point to it
    out.attrs = {
        'title': 'Plankton-biomass-weighted vertical means of NEMO-ERSEM AMM7 output',
        'source': os.path.abspath(args.source),
        'history': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {" ".join(sys.argv)}',
    }

    ny, nx = out.sizes['y'], out.sizes['x']
    encoding = {name: {'dtype': 'float32', '_FillValue': FILL_VALUE,
                       'chunksizes': (1, ny, nx), 'zlib': args.compress}
                for name in out.data_vars}

    # Write to a temporary file first so an interrupted run never leaves a truncated target behind.
    partial = args.target + '.part'
    job = out.to_netcdf(partial, encoding=encoding, unlimited_dims=[TIME], compute=False)
    print(f'Writing {args.target}...')
    with ProgressBar():
        job.compute()
    os.replace(partial, args.target)
    print('Done.')


if __name__ == '__main__':
    main()
