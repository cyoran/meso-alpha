import os
import glob
import sys

import warnings
warnings.filterwarnings('ignore', category=UserWarning)

import dask
import logging
import numpy as np
import xarray as xr
from distributed import Client

from compute_ingredients import compute_ingredients, g0


if __name__ == "__main__":
    client = Client(
        n_workers=2, 
        threads_per_worker=1,
        memory_limit='2GB', 
        silence_logs=logging.ERROR
    )
    # print(client)

    root_dir = "/home/yoran/masters_files/dados/ERA5/UHI_13DEC2018_analysis"

    pressure_data = f"{root_dir}/UHI-13DEC2018-pressure.nc"
    surface_data  = f"{root_dir}/UHI-13DEC2018-surface.nc"

    ## TODO: later, as mentioned in the tutorial, yet would be interesting to transpose the matrix to make the x-axis bigger...
    chunks = {"y": 30, "x": 15}

    ## By default, I will be setting float32 precision. It is faster...
    storm_time = "2018-12-13 18:00"

    pds = xr.open_dataset(pressure_data).sel(time=storm_time).astype("float32")[["u", "v", "t", "q", "z"]]
    ## Assuming the ERA5 data has increasing values of pressure level as vertical coordinate. So invert this!
    pds = pds.isel(plev=slice(None, None, -1))
    pds["gh"] = pds["z"]/g0

    ## By reading the surface data, I have to make sure pds and sds have the same variables name...
    sds = xr.open_dataset(surface_data).sel(time=storm_time).astype("float32")[["10v", "10u", "2d", "2t", "sp", "z"]]

    sds["gh"] = sds["z"]/g0

    sds["e"] = 611.2*np.exp((17.625*(sds["2d"]-273.15))/(243.04 + (sds["2d"]-273.15)))
    sds["q"] = (0.62198*sds["e"])/(sds["sp"] - 0.37802*sds["e"])

    sds = xr.Dataset({
                    "u":sds["10u"],
                    "v":sds["10v"],
                    "t":sds["2t"],
                    "p":sds["sp"],
                    "q":sds["q"],
                    "gh":sds["gh"]})

    # pstrip = pds.isel(lat=59, lon=216)
    # sstrip = sds.isel(lat=59, lon=216)
    # # print(pstrip, sstrip)

    # mask = pstrip.plev < (sstrip.p - 500.0) ### This assures the pressure levels is masked towards surface pressure minus a 5 hPa buffer
    # tmpk = np.concatenate(([sstrip.t], pstrip.t[mask].to_numpy()), dtype=np.float32)
    # print(tmpk)
    # print(pds.plev)


    ### Here we finally compute the ingredients
    # input_core_dims = [
    # ["plev"], [],
    # ["plev"], [],
    # ["plev"], [],
    # ["plev"], [],
    # ["plev"], [],
    # ["plev"], [],
    # ]

    # output_core_dims = [
    #     [],[],
    #     [],[],
    #     [],[],
    #     [],[],
    #     #[],[],
    #     [],[]
    # ]

    # output_dtypes = [
    #     np.float32, np.float32, 
    #     np.float32, np.float32,
    #     np.float32, np.float32,
    #     np.float32, np.float32,
    #     #np.float32, np.float32,
    #     np.float32, np.float32
    # ]

    # result_func = xr.apply_ufunc(
    #     compute_ingredients, 
    #     pds["plev"], sds["p"], pds["gh"], sds["gh"],
    #     pds["t"], sds["t"], pds["q"], sds["q"],
    #     pds["u"], sds["u"], pds["v"], sds["v"],
    #     input_core_dims=input_core_dims,
    #     output_core_dims=output_core_dims,
    #     vectorize=True,
    #     dask="parallelized",
    #     output_dtypes=output_dtypes,
    # )

    # output_names = [
    #     "mixed_layer_cape", "mixed_layer_cinh", 
    #     "most_unstable_layer_cape", "most_unstable_layer_cinh",
    #     "downdraft_cape", "downdraft_cinh",
    #     "effective_layer_stp", "effective_inflow_layer_height_bottom_agl",
    #     "effective_inflow_layer_height_top_agl", "effective_srh",
    #     "effective_bulk_wind_difference_u", "effective_bulk_wind_difference_v",
    # ]

    # result_dict = {name: data for name, data in zip(output_names, result_func)}
    # result_ds = xr.Dataset(result_dict)
    # result_ds = result_ds.compute()

    # result_ds.to_netcdf("ERA5-meso.nc")

