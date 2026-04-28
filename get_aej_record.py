import iris
import numpy as np
import xarray as xr
import pandas as pd
import glob
import os
import glob
import warnings
import argparse
import itertools
import calendar
from multiprocessing import Pool
import metpy.calc as mpcalc
from metpy.units import units
from dynamics import *
warnings.filterwarnings("ignore")


def tb_from_olr(OLR):
    a = 1.228
    b = -1.106e-3
    sigma = 5.67e-8 # W m^-2 K^-4
    tf = (OLR/sigma)**0.25
    Tb = (-a + np.sqrt(a**2 + 4*b*tf))/(2*b)
    return Tb

def load_file(date,var_name,sim="n1280_GAL9",relon=True,p=slice(None,None),stream="c"):
    date_str="%04d%02d%02d"%(date.year,date.month,date.day)
    tidx=int(date.hour/12)*12

    if sim=="CTC_km4p4_RAL3P3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/10km-GAL9-nest/CTC_km4p4_RAL3P3/field.pp/apver{}.pp/CTC_km4p4_RAL3P3.n1280_GAL9_nest.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[-1]).sel(latitude=slice(5,30))
    elif sim=="n2560_RAL3p3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/5km-RAL3/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[-1]).sel(latitude=slice(5,30))
    elif sim=="n2560_RAL3p3_tuned":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/5km-RAL3p3-tuned/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3_tuned.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(5,30))
    elif sim=="n1280_10km-CoMA9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-CoMA9/glm/field.pp/apver{}.pp/glm.n1280_CoMA9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(5,30))
    elif sim=="n1280_GAL9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-GAL9/glm/field.pp/apver{}.pp/glm.n1280_GAL9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[-1]).sel(latitude=slice(5,30))

    if stream=="c" or stream=="d":
        ds=ds.sel(pressure=p)
        
    if relon:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-20,15))
    if args.coarsen is not None:
        # For vertical profile data - coarsen to 0.5 degrees and restrict to 6 hourly timesteps (same as TRACK)
        lons,lats=np.arange(-85,55.5,0.5),np.arange(-5,45.5,0.5)
        if stream=="c" or stream=="d":
            ds=ds[ds.time.dt.hour.isin(np.arange(0,24,6))].interp(longitude=lons).interp(latitude=lats)
        else:
            ds=ds.interp(longitude=lons).interp(latitude=lats)
    return ds.drop(["forecast_reference_time","forecast_period"])

# AEJ domain crops happen inside load_file

def parallelise(idx):
    period_seg=period[idx*fact:(idx+1)*fact]

    aej_lats=[]
    aej_strengths=[]
    for date in period_seg:
        print(date)
            
        for hr in [0,12]: # native UM files cover 12hr periods
            u=load_file(date+pd.Timedelta(hr,"h"),"x_wind",p=slice(600,800),sim=sim,stream="c"
                       ).mean(dim="longitude").min(dim="pressure")
            aej_lats.append(u.idxmin(dim="latitude"))
            aej_strengths.append(u.min(dim="latitude"))

    aej_lats=xr.concat(aej_lats,dim="time").rename("aej_lat")
    aej_strengths=xr.concat(aej_strengths,dim="time").rename("aej_strength")
    df=pd.concat([aej_lats.to_dataframe(),
                  aej_strengths.to_dataframe()],axis=1)
    return df


#########################################################################
parser = argparse.ArgumentParser()
parser.add_argument("-s", "--sim", required=False, default="n1280_GAL9")
parser.add_argument("-c", "--coarsen", required=False)
parser.add_argument("-y", "--year", required=False, type=int)
args = parser.parse_args()
##########################################################################

sim=args.sim

if sim!="ERA5":
    period=pd.date_range("2020-06-01","2020-10-31")
    fact=int(len(period)/15)
    
    psize=16
    p=Pool(psize)
    out=p.map(parallelise,np.arange(psize))
    pd.concat(out).sort_values(by="time").to_csv(f"~/Huracan/Seed_vortices/Tables/{sim}_aej_record.csv")

else:
    year=args.year
    u=xr.open_dataset(f"/gws/ssde/j25b/huracan/data/bmaybee/ERA5_data/ERA5_WAf_daily_u850-600_{year}.nc")
    period=pd.date_range(f"{year}-06-01",f"{year}-10-31")
    u=u.assign_coords(time=period)
    aej_lats=[]
    aej_strengths=[]
    for date in period:
        print(date)
        uD=u.u_component_of_wind.sel(time=date).mean(dim=["longitude","level"])
        aej_lats.append(uD.idxmin(dim="latitude"))
        aej_strengths.append(uD.min(dim="latitude"))
        
    aej_lats=xr.concat(aej_lats,dim="time").rename("aej_lat")
    aej_strengths=xr.concat(aej_strengths,dim="time").rename("aej_strength")
    df=pd.concat([aej_lats.to_dataframe(),aej_strengths.to_dataframe()],axis=1)
    df.to_csv(f"~/Huracan/Seed_vortices/Tables/era5_{year}_aej_record.csv")