import os

import numpy as np

from nwsspc.sharp.calc import constants, parcel, thermo, params, winds, layer, interp

g0 = 9.08665    ## Gravity acceleration constant

### Here I'm using the exact same function in the SHARPlib HRRR example notebook.
### Some modifications are implemented to afford the left-movers supercells in South America.
def compute_ingredients(
        p_press, p_sfc, gh_press, gh_sfc, 
        t_press, t_sfc, q_press, q_sfc, 
        u_press, u_sfc, v_press, v_sfc, 
        lut_data=None
):
    def qc(val):
        if (val == constants.MISSING): return np.nan
        else: return val

    ## Herein I'll be masking my data
    mask = p_press < (p_sfc - 200.0) ## This assures the pressure levels is masked towards surface pressure minus a 2 hPa buffer

    pres = np.concatenate(([p_sfc], p_press[mask]), dtype=np.float32)
    tmpk = np.concatenate(([t_sfc], t_press[mask]), dtype=np.float32)
    spfh = np.concatenate(([q_sfc], q_press[mask]), dtype=np.float32)
    uwin = np.concatenate(([u_sfc], u_press[mask]), dtype=np.float32)
    vwin = np.concatenate(([v_sfc], v_press[mask]), dtype=np.float32)
    hght = np.concatenate(([gh_sfc], gh_press[mask]), dtype=np.float32)


    ### The following code-block implements Peters (2023) ECAPE function.

    ### This section is used to compute ingredients from the SHARPlib package...

    # NWP data let specific humidity equal exactly zero. 
    # This can cause problems with dewpoint, so instead, 
    # just set it to a very small value...
    mixr = thermo.mixratio(spfh)
    mixr[mixr < constants.TOL] = constants.TOL
    
    theta = thermo.theta(pres, tmpk)
    vtmp = thermo.virtual_temperature(tmpk, mixr)
    dwpk = thermo.temperature_at_mixratio(mixr, pres)

    ## Getting the mixed-layer Parcel
    mix_lyr = layer.PressureLayer(
        pres[0], pres[0] - 10000.0
    )
    mlpcl = parcel.Parcel.mixed_layer_parcel(
        mix_lyr,
        pres,
        theta,
        mixr
    )

    ## Getting the Most Unstable Parcel
    # mupcl = parcel.Parcel.most_unstable_parcel()

    ## If a lookup table is not provided,
    ## construct a parcel lifter for use
    lifter = None
    if lut_data is None:
        lifter = parcel.lifter_cm1()
        lifter.ma_type = thermo.adiabat.pseudo_liq
        lifter.converge = 0.15 # K
        lifter.pressure_incr = 500.0 # 5 hPa
    else:
        lifter = parcel.lifter_lut(lut_data)
        
    # lift the parcel and get CAPE/CINH
    pcl_vtmp = mlpcl.lift_parcel(lifter, pres)
    pcl_buoy = thermo.buoyancy(pcl_vtmp, vtmp)
    cape, cinh = mlpcl.cape_cinh(pres, hght, pcl_buoy)

    # dcape, dcinh = parcel.DowndraftParcel.lower_parcel(pres, hght, dwpk)

    # Get the LCL height in meters AGL
    mllcl_hght = interp.interp_pressure(
        mlpcl.lcl_pressure,
        pres,
        hght
    ) - hght[0]

    # Get the effective inflow layer
    mupcl = parcel.Parcel() ## TODO: this is actually the SBCAPE, fix to MUCAPE.
    eil = params.effective_inflow_layer(
        lifter,
        pres,
        hght,
        tmpk,
        dwpk,
        vtmp,
        mupcl=mupcl
    )
    
    eil_hght = layer.pressure_layer_to_height(
        eil,
        pres,
        hght
    )

    # Get the storm relative helicity 
    storm_mtn = params.storm_motion_bunkers(
        pres,
        hght,
        uwin,
        vwin,
        eil, 
        mupcl
        # leftMover=True
    )
    esrh = winds.helicity(
        eil,
        storm_mtn,
        pres,
        uwin,
        vwin
    )

    ebwd_cmp = params.effective_bulk_wind_difference(
        pres, 
        hght,
        uwin,
        vwin,
        eil,
        mupcl.eql_pressure
    )

    ebwd = winds.vector_magnitude(ebwd_cmp.u, ebwd_cmp.v)
    
    stp = params.significant_tornado_parameter(
        mlpcl,
        mllcl_hght,
        esrh,
        ebwd
    )

    return mlpcl.cape, mlpcl.cinh, mupcl.cape, mupcl.cinh, stp, qc(eil_hght.bottom), qc(eil_hght.top), qc(esrh), qc(ebwd_cmp.u), qc(ebwd_cmp.v)