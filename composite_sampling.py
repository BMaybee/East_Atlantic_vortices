import huracanpy
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import pandas as pd
import glob
from scipy import stats
import iris
import metpy.calc as mpcalc
from metpy.units import units
from scipy.ndimage import label
from multiprocessing import Pool
import warnings
import argparse
import pickle
from pathlib import Path
import classes
import calendar
import sys
warnings.filterwarnings("ignore")


def load_file(date,var_name,sim="n1280_GAL9",relon=True,p=slice(None,None),stream="c"):
    date_str="%04d%02d%02d"%(date.year,date.month,date.day)
    tidx=int(date.hour/12)*12

    if sim=="CTC_km4p4_RAL3P3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/10km-GAL9-nest/CTC_km4p4_RAL3P3/field.pp/apver{}.pp/CTC_km4p4_RAL3P3.n1280_GAL9_nest.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[-1]).sel(latitude=slice(-10,35))
    elif sim=="n2560_RAL3p3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/5km-RAL3/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[-1]).sel(latitude=slice(-10,35))
    elif sim=="n2560_RAL3p3_tuned":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/5km-RAL3p3-tuned/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3_tuned.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))
    elif sim=="n1280_10km-CoMA9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-CoMA9/glm/field.pp/apver{}.pp/glm.n1280_CoMA9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))
    elif sim=="n1280_GAL9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-GAL9/glm/field.pp/apver{}.pp/glm.n1280_GAL9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[-1]).sel(latitude=slice(-10,35))
        
    if stream=="c" or stream=="d":
        ds=ds.sel(pressure=p)
    if relon:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-55,35))
    return ds

# Reads in MCS tracks from csullio's tracks in pickle format
def get_mcs_tracks(dirpath):
    pkl_paths = sorted(dirpath.glob('tracks_*.p'))
    print([p.name for p in pkl_paths])
        
    tracks=[]
    for i in np.arange(5,9): # corresponds to JASO files from list
        with pkl_paths[i].open('rb') as f:
            mtracks=pickle.load(f)
            mtracks=[track for track in mtracks if track.is_in_region(dict(lons=(-30,60), lats=(-10,45) ))]
            tracks=tracks+mtracks
    
    df={}
    df["time"]=[storm.time for track in tracks for storm in track.get_storms()]
    df["stormID"]=[storm.storm for track in tracks for storm in track.get_storms()]
    df["clon"]=[storm.centroidlon for track in tracks for storm in track.get_storms()]
    df["clat"]=[storm.centroidlat for track in tracks for storm in track.get_storms()]
    df["area"]=[storm.area for track in tracks for storm in track.get_storms()]
    df["rain_max"]=[storm.maxpr for track in tracks for storm in track.get_storms()]
    df["rain_mean"]=[storm.meanpr for track in tracks for storm in track.get_storms()]
    df["tmin"]=[storm.minTb for track in tracks for storm in track.get_storms()]
    
    df=pd.DataFrame(df)
    df["time"]=pd.to_datetime(df["time"])
    df["area"]=100*df["area"]
    df=df[df["area"]>20000]
    return df

# Full DY3 period for putting nice time coords on AEW tracks
dy3_period=pd.date_range("20200120 00:00","20210301 00:00",freq="6h")

def load_track_aews(file):
    waves = huracanpy.load(file, source="TRACK")
    waves = waves.hrcn.add_is_land()

    # Zoom in on summertime NATL basin
    waves["lon"] = ((waves.lon + 180) % 360) - 180
    waves = waves.where((waves.lon>-20) & (waves.lon<50) & (waves.lat>0) & (waves.lat<35), drop=True)
    waves["time"] = xr.apply_ufunc(lambda i : dy3_period[i], waves.time.astype(int))
    waves = waves.where(waves.time.dt.month.isin([5,6,7,8,9,10]),drop=True)

    # Apply filters from Hodges & Thorncrof 2000 (>2 day lifetime, travel > 1000km)
    ltimes=waves.time.groupby(waves.track_id).count()
    waves=waves.where(waves.track_id.isin(ltimes[ltimes>8].track_id),drop=True)
    
    waves["distances"]=waves.hrcn.get_distance()
    prop_dists=waves.distances.groupby(waves.track_id).sum()
    waves=waves.where(waves.track_id.isin(prop_dists.track_id[prop_dists>1e6]),drop=True)
    return waves

# not used in paper
def mcs_sampling(idx):
    period_seg=period[idx*fact:(idx+1)*fact]
    field_vars=["area","tmin","rain_max","rain_mean","mcs_count","aew_count"]
    latbins,lonbins=np.arange(-10,12),np.arange(-10,12)
    
    comp={}
    for field in field_vars:
        comp[field]=np.zeros((4,21,21))

    print(idx)
    for tstamp in period_seg:
        waves_t=waves.where(waves.time==tstamp,drop=True)
        if len(waves_t.record)==0:
            continue
        mcs_t=mcs_data[(mcs_data.time>tstamp-pd.Timedelta(3,"h")) & (mcs_data.time<tstamp+pd.Timedelta(3,"h"))]
        tidx=int(tstamp.hour/6)
        
        for r in waves_t.record:
            clon,clat=float(waves_t.sel(record=r).lon),float(waves_t.sel(record=r).lat)
            wave_mcs=mcs_t[(mcs_t.clon>clon-10) & (mcs_t.clon<clon+10) & (mcs_t.clat<clat+10) & (mcs_t.clat>clat-10)]
            if len(wave_mcs)>0:
                for var in field_vars[:-2]:
                    d=stats.binned_statistic_2d(wave_mcs.clat-clat,wave_mcs.clon-clon,wave_mcs[var],"mean",bins=[latbins,lonbins])
                    comp[var][tidx,:,:] = np.nansum((comp[var][tidx,:,:],d.statistic), axis=0)
                d=stats.binned_statistic_2d(wave_mcs.clat-clat,wave_mcs.clon-clon,wave_mcs["area"],"count",bins=[latbins,lonbins])
                # no nansum protection needed here as all count values finite
                comp["mcs_count"][tidx,:,:] = comp["mcs_count"][tidx,:,:] + d.statistic
                comp["aew_count"][tidx,:,:] = comp["aew_count"][tidx,:,:] + np.sign(d.statistic)

    
    for field in field_vars:
        comp[field]=xr.DataArray(comp[field],coords=[np.arange(0,24,6),latbins[:-1],lonbins[:-1]],dims=["hour","lat","lon"],name=field)

    comp=[comp[field] for field in field_vars]
    comp=xr.merge(comp)
    return comp


def composite_field(field,clat,clon,ll_border=7.5,size=151,err=True):
    #relies on data with coordinates in form (pressure,latitude,longitude), where lat and lon are both ascending.
    s=len(field.shape)
    if s==2:
        field=field.expand_dims("pressure",axis=0)
    
    field_comp=field.sel(latitude=slice(clat-ll_border-0.1,clat+ll_border),
                         longitude=slice(clon-ll_border-0.1,clon+ll_border))[:,:size,:size]

    if field_comp.shape[-1] != size or field_comp.shape[-2] != size and err==True:
        print("Composite sampling error, ",field_comp.shape,clat,clon)
        return
    
    if s==2:
        field_comp=field_comp.isel(pressure=0)
    return field_comp


# upscale energy transfer; not used in paper
def lossett_composites(idx):
    period_seg=period[idx*fact:(idx+1)*fact]
    print(period_seg)
    
    comp={}
    for p in [850,600,200]:
        comp["deltaDl_%s"%p]=np.zeros((151,151))
        comp["deltaDl_%s_count"%p]=np.zeros((151,151))

    counter=-100
    for tstamp in period_seg:
        tstamp=pd.Timestamp(tstamp)
        if 0 < tstamp.hour < 15:
            continue
            
        dayofyear=(tstamp-pd.Timedelta(3,"h")).dayofyear
        if counter!=dayofyear:
            counter=dayofyear
            print(tstamp)
            Dl_850=xr.open_dataset(f"/gws/nopw/j04/kscale/LoSSETT_data/DYAMOND3_v0p2/global_{sim}/p0850/glm.{sim2}_inter_scale_transfer_of_kinetic_energy_Lmin_%05d_Lmax_%05d_202009%02dT12_50S-50N_p0850.nc"%(nf1,nf2,tstamp.day)
                                  ).Dl_u.isel(pressure=0)
            Dl_850=Dl_850.assign_coords(longitude=(((Dl_850.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-30,35), latitude=slice(0,25))
            Dt=(Dl_850.sel(length_scale=250e3,method="nearest")-Dl_850.sel(length_scale=100e3,method="nearest")).transpose("time","latitude","longitude")
            Dl_850=Dt.interp(latitude=np.arange(0,25.1,0.1),longitude=np.arange(-30,35,0.1))
            
            Dl_600=xr.open_dataset(f"/gws/nopw/j04/kscale/LoSSETT_data/DYAMOND3_v0p2/global_{sim}/p0600/glm.{sim2}_inter_scale_transfer_of_kinetic_energy_Lmin_%05d_Lmax_%05d_202009%02dT12_50S-50N_p0600.nc"%(nf1,nf2,tstamp.day)
                                  ).Dl_u.isel(pressure=0)
            Dl_600=Dl_600.assign_coords(longitude=(((Dl_600.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-30,35), latitude=slice(0,25))
            Dt=(Dl_600.sel(length_scale=250e3,method="nearest")-Dl_600.sel(length_scale=100e3,method="nearest")).transpose("time","latitude","longitude")
            Dl_600=Dt.interp(latitude=np.arange(-5,25.1,0.1),longitude=np.arange(-30,35,0.1))
            
            Dl_200=xr.open_dataset(f"/gws/nopw/j04/kscale/LoSSETT_data/DYAMOND3_v0p2/global_{sim}/p0200/glm.{sim2}_inter_scale_transfer_of_kinetic_energy_Lmin_%05d_Lmax_%05d_202009%02dT12_50S-50N_p0200.nc"%(nf1,nf2,tstamp.day)
                                  ).Dl_u.isel(pressure=0)
            Dl_200=Dl_200.assign_coords(longitude=(((Dl_200.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-30,35), latitude=slice(0,25))
            Dt=(Dl_200.sel(length_scale=250e3,method="nearest")-Dl_200.sel(length_scale=100e3,method="nearest")).transpose("time","latitude","longitude")
            Dl_200=Dt.interp(latitude=np.arange(0,25.1,0.1),longitude=np.arange(-30,35,0.1))

            Dt=xr.merge([Dl_850.rename("850"),Dl_600.rename("600"),Dl_200.rename("200")],compat="override")

        troughs=waves.where(waves.time==tstamp,drop=True)
        for rec in troughs.record:
            clat,clon=float(troughs.lat.sel(record=rec)),float(troughs.lon.sel(record=rec))
            for p in [850,600,200]:
                try:
                    arr=composite_field(Dt[str(p)].sel(time=tstamp),clat,clon).values
                    comp["deltaDl_%s"%p] = np.nansum((comp["deltaDl_%s"%p],arr), axis=0)
                    comp["deltaDl_%s_count"%p] = comp["deltaDl_%s_count"%p] + (~np.isnan(arr)).astype(int)
                except:
                    print("fail",rec)
                    continue

    for var in list(comp.keys()):
        comp[var] = xr.DataArray(comp[var],coords=[np.arange(-7.5,7.51,0.1),np.arange(-7.5,7.51,0.1)],
                                       dims=["lat","lon"],name=var)
    # Convert comp dictionary (now one dataArray per variable + its count + its anom) into a single dataset
    comp=[comp[field] for field in list(comp.keys())]
    comp=xr.merge(comp)
    # Output - a dataset of composites for each period_segment
    return comp


def get_climatologies(month,var_list):
    clim_dict={}
    for var in var_list:
        if var=="tcw":
            clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_tcw_0p5deg.nc")["m01s30i461"]
        else:
            clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_{var
                            }_plevs_0p5deg.nc")[var].sel(pressure=slice(600,925))[:,::-1,:,:]
        clim_dict[var+"_"+month]= clim.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))

    return clim_dict

def thermodynamics_composites(idx): # MAKE COMPOSITES OF THERMO FIELDS AND ANOMALIES; INCLUDE PRECIP
    period_seg=period[idx*fact:(idx+1)*fact]
    if len(period_seg)==0:
        print("period seg problem")
        print(idx,period_seg)
        sys.exit()
    
    comp={}
    for var in field_vars:#[:-2]: TEMP TEMP TEMP
        comp[var]=np.zeros((4,151,151))
        comp[var+"_count"]=np.zeros((4,151,151))
    for var in ["cape","cin"]:
        comp[var]=np.zeros((4,14,14))
        comp[var+"_count"]=np.zeros((4,14,14))

    month=calendar.month_abbr[pd.Timestamp(period_seg[0]).month]
    clim_dict = get_climatologies(month,["specific_humidity","air_temperature","tcw","equivalent_potential_temperature"])
    counter=-100
    for tstamp in period_seg:
        tstamp=pd.Timestamp(tstamp)
        print(tstamp,len(waves.where(waves.time==tstamp,drop=True)))
        if calendar.month_abbr[tstamp.month]!=month:
            month=calendar.month_abbr[tstamp.month]
            clim_dict = get_climatologies(month,["specific_humidity","air_temperature","tcw","equivalent_potential_temperature"])

        tstampProx=tstamp-pd.Timedelta(3,"h")
        #if tstamp.hour==0 or tstamp.hour==12 or spacer==0:
        if counter!=tstampProx.dayofyear + 0.5*int(tstampProx.hour/12):
            data_dict={}
            counter=tstampProx.dayofyear + 0.5*int(tstampProx.hour/12)
            #date=tstamp.replace(hour=int(tstamp.hour/12)+tstamp.hour%12)
            q=load_file(tstampProx,"specific_humidity",p=slice(100,950),sim=sim,stream="c").compute()
            T=load_file(tstampProx,"air_temperature",p=slice(100,950),sim=sim,stream="d").compute()
            tcw=load_file(tstampProx,"m01s30i461",sim=sim,stream="b").compute()

            q=q.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))[:,::-1,:,:]
            T=T.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))[:,::-1,:,:]
            tcw=tcw.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))

            pvals=T.pressure.values
            Td=mpcalc.dewpoint_from_specific_humidity(pvals[None:,None,None] * units("hPa"), T, q)
            theta_e=mpcalc.equivalent_potential_temperature(pvals[None:,None,None] * units("hPa"), T, Td).metpy.dequantify()

        troughs=waves.where(waves.time==tstamp,drop=True)
        if len(troughs)==0:
            continue

        data_dict["q"]=q.sel(time=tstamp,pressure=slice(925,600))
        data_dict["qAnom"]=data_dict["q"] - clim_dict["specific_humidity_"+month].sel(hour=tstamp.hour)
        data_dict["t"]=T.sel(time=tstamp,pressure=slice(925,600)) 
        data_dict["tAnom"] = data_dict["t"] - clim_dict["air_temperature_"+month].sel(hour=tstamp.hour)
        data_dict["tcw"]=tcw.sel(time=tstamp)
        data_dict["tcwAnom"] = data_dict["tcw"] - clim_dict["tcw_"+month].sel(hour=tstamp.hour)
        data_dict["thetaE"]=(theta_e.sel(time=tstamp,pressure=slice(925,600))) 
        data_dict["thetaEAnom"] = data_dict["thetaE"] - clim_dict["equivalent_potential_temperature_"+month].sel(hour=tstamp.hour)
            
        for rec in troughs.record:
            clat,clon=float(troughs.lat.sel(record=rec)),float(troughs.lon.sel(record=rec))
            tidx=int(tstamp.hour/6)
            
            for var in field_vars[:-2]:
                try:
                    p=int(var.split("_")[-1])
                    arr=composite_field(data_dict[var.split("_")[0]].sel(pressure=p),clat,clon).values
                except:
                    arr=composite_field(data_dict[var],clat,clon).values
                comp[var][tidx,:,:] = np.nansum((comp[var][tidx,:,:],arr), axis=0)
                comp[var+"_count"][tidx,:,:] = comp[var+"_count"][tidx,:,:] + (~np.isnan(arr)).astype(int)
            
            # CAPE/CIN composites - since expensive, do over a reduced area
            T_comp=composite_field(T.sel(time=tstamp),clat,clon)[:,5:,5:].coarsen(latitude=10,longitude=10,boundary="trim").mean()
            q_comp=composite_field(q.sel(time=tstamp),clat,clon)[:,5:,5:].coarsen(latitude=10,longitude=10,boundary="trim").mean()
            
            pvalsC=np.ones(T_comp.shape)
            for i,p in enumerate(T_comp.pressure.values):
                pvalsC[i,:,:]=p*pvalsC[i,:,:]
            Td_comp = mpcalc.dewpoint_from_specific_humidity(pvalsC * units("hPa"), T_comp, q_comp)

            arr_cape=np.ones(T_comp.shape[1:])
            arr_cin=np.ones(T_comp.shape[1:])
            for i in range(T_comp.shape[1]):
                for j in range(T_comp.shape[2]):
                    try:
                        parc=mpcalc.parcel_profile(pvalsC[:,i,j]*units("hPa"),T_comp[0,i,j]*units("K"),Td_comp[0,i,j])
                        cpe=mpcalc.cape_cin(pvalsC[:,i,j]*units("hPa"),T_comp[:,i,j]*units("K"),Td_comp[:,i,j],parc)
                        arr_cape[i,j]=cpe[0].magnitude
                        arr_cin[i,j]=cpe[1].magnitude
                    except:
                        arr_cape[i,j],arr_cin[i,j]=np.nan,np.nan
            comp["cape"][tidx,:,:] = np.nansum((comp["cape"][tidx,:,:],arr_cape), axis=0)
            comp["cape_count"][tidx,:,:] = comp["cape_count"][tidx,:,:] + (~np.isnan(arr_cape)).astype(int)
            comp["cin"][tidx,:,:] = np.nansum((comp["cin"][tidx,:,:],arr_cin), axis=0)
            comp["cin_count"][tidx,:,:] = comp["cin_count"][tidx,:,:] + (~np.isnan(arr_cin)).astype(int)

            
    for var in list(comp.keys()):
        try:
            comp[var] = xr.DataArray(comp[var],coords=[np.arange(0,24,6),np.arange(-7.5,7.51,0.1),np.arange(-7.5,7.51,0.1)],
                                       dims=["hour","lat","lon"],name=var)
        except:
            comp[var] = xr.DataArray(comp[var],coords=[np.arange(0,24,6),np.arange(-6.5,7),np.arange(-6.5,7)],
                                       dims=["hour","lat_ins","lon_ins"],name=var)
    # Convert comp dictionary (now one dataArray per variable + its count + its anom) into a single dataset
    comp=[comp[field] for field in list(comp.keys())]
    comp=xr.merge(comp)
    # Output - a dataset of composites for each period_segment
    return comp


def dynamics_composites(idx):
    period_seg=period[idx*fact:(idx+1)*fact]
    if len(period_seg)==0:
        print("period seg problem")
        sys.exit()
    
    comp={}
    for var in field_vars:
        comp[var]=np.zeros((4*hfact,151,151))
        comp[var+"_count"]=np.zeros((4*hfact,151,151))
        

    counter=-100
    for tstamp in period_seg:
        tstamp=pd.Timestamp(tstamp)
        print(tstamp,len(waves.where(waves.time==tstamp,drop=True)))            

        tstampProx=tstamp-pd.Timedelta(3,"h")
        #if tstamp.hour==0 or tstamp.hour==12 or spacer==0:
        if counter!=tstampProx.dayofyear + 0.5*int(tstampProx.hour/12):
            data_dict={}
            counter=tstampProx.dayofyear + 0.5*int(tstampProx.hour/12)
            u=load_file(tstampProx,"x_wind",p=slice(200,900),sim=sim,stream="c").compute()
            v=load_file(tstampProx,"y_wind",p=slice(200,900),sim=sim,stream="c").compute()
            eta=mpcalc.vorticity(u.sel(pressure=[600,850]),v.sel(pressure=[600,850])).metpy.dequantify()
            div=mpcalc.divergence(u.sel(pressure=[600,850]),v.sel(pressure=[600,850])).metpy.dequantify()
            w=load_file(tstampProx,"upward_air_velocity",p=slice(200,900),sim=sim,stream="c").compute()
            w=w.interp(latitude=u.latitude,longitude=u.longitude)

            T=load_file(tstampProx,"air_temperature",p=slice(200,900),sim=sim,stream="d").compute()
            T=T.interp(latitude=u.latitude,longitude=u.longitude)
            theta=mpcalc.potential_temperature(T.pressure.values[None,:,None,None] * units("hPa"), T)
            pv = mpcalc.potential_vorticity_baroclinic(theta, T.pressure.values[None,:,None,None
                                                            ] * units("hPa"), u, v).metpy.dequantify()
            Z=load_file(tstampProx,"geopotential_height",p=[600,850],sim=sim,stream="d").compute()
            q=load_file(tstampProx,"specific_humidity",p=slice(200,900),sim=sim,stream="c").compute()
            mr=mpcalc.mixing_ratio_from_specific_humidity(q)
            mass_flux=w*mpcalc.density(w.pressure.values[:,None,None] * units("hPa"), T, mr).metpy.dequantify()
            
            data_dict["w"]=w.sel(pressure=[200,600,850]).interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["massFlux"]=mass_flux.sel(pressure=[300,600,800]).interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["Z"]=Z.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["u"]=u.sel(pressure=[600,850]).interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["v"]=v.sel(pressure=[600,850]).interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["vorticity"]=eta.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["divergence"]=div.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["pv"]=pv.sel(pressure=[600,850]).interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
        
        troughs=waves.where(waves.time==tstamp,drop=True)
        if len(troughs)==0:
            continue
        
        for rec in troughs.record:
            clat,clon=round(float(troughs.lat.sel(record=rec))),round(float(troughs.lon.sel(record=rec)))
            tidx=int(tstamp.hour/6/hfact)

            for var in field_vars:
                try:
                    p=int(var.split("_")[-1])
                    arr=composite_field(data_dict[var.split("_")[0]].sel(time=tstamp,pressure=p),clat,clon).values
                except:
                    arr=composite_field(data_dict[var].sel(time=tstamp),clat,clon).values
                if arr.shape[0]==2:
                    arr=arr[0,:,:]
                
                comp[var][tidx,:,:] = np.nansum((comp[var][tidx,:,:],arr), axis=0)
                comp[var+"_count"][tidx,:,:] = comp[var+"_count"][tidx,:,:] + (~np.isnan(arr)).astype(int)
                
                #if var+"_anom" in list(comp.keys()):
                #    arr=composite_field(data_dict[var+"_anom"].sel(time=tstamp),clat,clon).values
                #    comp[var+"_anom"][tidx,:,:,:] = np.nansum((comp[var+"_anom"][tidx,:,:,:],arr), axis=0)


    for var in list(comp.keys()):
        comp[var] = xr.DataArray(comp[var],coords=[np.arange(0,24,6/hfact),np.arange(-7.5,7.51,0.1),np.arange(-7.5,7.51,0.1)],
                                       dims=["hour","lat","lon"],name=var)
    # Convert comp dictionary (now one dataArray per variable + its count + its anom) into a single dataset
    comp=[comp[field] for field in list(comp.keys())]
    comp=xr.merge(comp)
    # Output - a dataset of composites for each period_segment
    return comp

# "Energy" is a bit of a catch-all here; its terms that appear in DSE budget, i.e. radiative fluxes and precip
def energy_composites(idx):
    period_seg=period[idx*fact:(idx+1)*fact]
    if len(period_seg)==0:
        print("period seg problem")
        sys.exit()
    
    comp={}
    for var in field_vars:
        comp[var]=np.zeros((4*hfact,151,151))
        comp[var+"_count"]=np.zeros((4*hfact,151,151))

    if sim=="n1280_GAL9" or sim=="n1280_10km-CoMA9":
        precip_var="precipitation_flux"
    else:
        precip_var="stratiform_rainfall_flux"
        

    counter=-100
    for tstamp in period_seg:
        tstamp=pd.Timestamp(tstamp)
        print(tstamp)            

        tstampProx=tstamp-pd.Timedelta(3,"h")
        #if tstamp.hour==0 or tstamp.hour==12 or spacer==0:
        if counter!=tstampProx.dayofyear + 0.5*int(tstampProx.hour/12):
            data_dict={}
            counter=tstampProx.dayofyear + 0.5*int(tstampProx.hour/12)
            #date=tstamp.replace(hour=int(tstamp.hour/12)+tstamp.hour%12)
            precip=load_file(tstampProx,precip_var,sim=sim,stream="b").compute()
            toa_lw=load_file(tstampProx,"toa_outgoing_longwave_flux",sim=sim,stream="a").compute()
            toa_sw=load_file(tstampProx,"toa_outgoing_shortwave_flux",sim=sim,stream="a").compute()
            sfc_lw=load_file(tstampProx,"surface_net_downward_longwave_flux",sim=sim,stream="a").compute()
            sfc_sw=load_file(tstampProx,"m01s01i202",sim=sim,stream="a").compute()
            shfx=load_file(tstampProx,"surface_upward_sensible_heat_flux",sim=sim,stream="a").compute()
            lhfx=load_file(tstampProx,"surface_upward_latent_heat_flux",sim=sim,stream="a").compute()
            
            data_dict["precip"]=precip.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["toa_lw"]=toa_lw.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["toa_sw"]=toa_sw.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["sfc_net_sw"]=sfc_sw.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["sfc_net_lw"]=sfc_lw.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["shfx"]=shfx.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))
            data_dict["lhfx"]=lhfx.interp(latitude=np.arange(-5,30.1,0.1),longitude=np.arange(-40,35,0.1))

            data_dict["T241_cover"]=xr.ufuncs.sign(data_dict["toa_lw"].where(data_dict["toa_lw"]<241).fillna(0))
            data_dict["T223_cover"]=xr.ufuncs.sign(data_dict["toa_lw"].where(data_dict["toa_lw"]<223).fillna(0))
        
        
        troughs=waves.where(waves.time==tstamp,drop=True)
        if len(troughs)==0:
            continue
        
        for rec in troughs.record:
            clat,clon=round(float(troughs.lat.sel(record=rec)),1),round(float(troughs.lon.sel(record=rec)),1)
            tidx=int(tstamp.hour/6/hfact)

            for var in field_vars:
                #print(var,data_dict[var].time.values,troughs.time.sel(record=rec))
                try:
                    p=int(var.split("_")[-1])
                    arr=composite_field(data_dict[var.split("_")[0]].sel(time=tstamp,pressure=p),clat,clon).values
                except:
                    arr=composite_field(data_dict[var].sel(time=tstamp,method="nearest"),clat,clon).values
                if arr.shape[0]==2:
                    arr=arr[0,:,:]
                
                comp[var][tidx,:,:] = np.nansum((comp[var][tidx,:,:],arr), axis=0)
                comp[var+"_count"][tidx,:,:] = comp[var+"_count"][tidx,:,:] + (~np.isnan(arr)).astype(int)
                
                #if var+"_anom" in list(comp.keys()):
                #    arr=composite_field(data_dict[var+"_anom"].sel(time=tstamp),clat,clon).values
                #    comp[var+"_anom"][tidx,:,:,:] = np.nansum((comp[var+"_anom"][tidx,:,:,:],arr), axis=0)


    for var in list(comp.keys()):
        comp[var] = xr.DataArray(comp[var],coords=[np.arange(0,24,6/hfact),np.arange(-7.5,7.51,0.1),np.arange(-7.5,7.51,0.1)],
                                       dims=["hour","lat","lon"],name=var)
    # Convert comp dictionary (now one dataArray per variable + its count + its anom) into a single dataset
    comp=[comp[field] for field in list(comp.keys())]
    comp=xr.merge(comp)
    # Output - a dataset of composites for each period_segment
    return comp
    
    

parser=argparse.ArgumentParser()
parser.add_argument("-f", "--fields")
parser.add_argument("-s", "--sim", required=False, default='n2560_RAL3p3')
parser.add_argument("-p", "--plev", required=False, default=700, type=int)
parser.add_argument("-v", "--vortex", required=False)
args = parser.parse_args()

fields=args.fields
sim=args.sim
plev=args.plev
vtype=args.vortex

hfact = 1 # parameter to account for different temporal frequency of TRACK vs MCS tracks
# Composite about AEW tracks
if args.vortex is None:
    vtype="AEW"
    try:
        waves=load_track_aews(f"/gws/ssde/j25b/cmip6_track/DYAMOND3/EW/DYAMOND3_{sim}_vor{plev}_T63/tr_trs_pos")
    except:
        waves=load_track_aews(f"/gws/ssde/j25b/cmip6_track/DYAMOND3/EW/DYAMOND3_{sim}_vor{plev}_T63/tr_trs_pos.gz")

# Composite about seed vortex tracks
elif "vortex" in vtype:
    file = f"/gws/ssde/j25b/cmip6_track/DYAMOND3/TC/DYAMOND3_{sim}_vor_vertavg_T63/tr_trs_pos.2day_addvor_addmslp_add10mw.new"
    variable_names = [
        *[f"vorticity_{n}hPa" for n in [850, 700, 600, 500, 400, 300, 200]],
        "mslp",
        "vmax_10m",
    ]
    vortices = huracanpy.load(file, source="TRACK", variable_names=variable_names)
    vortices = vortices.hrcn.add_is_land()
    
    vortices["lon"] = ((vortices.lon + 180) % 360) - 180
    vortices = vortices.where(vortices.time.dt.month.isin([7,8,9,10]),drop=True)
    if vtype=="WAf_vortex":
        waves = vortices.where((vortices.lon>-30) & (vortices.lon<-15) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    elif vtype=="EAt_vortex":
        waves = vortices.where((vortices.lon>-15) & (vortices.lon<0) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    elif vtype=="Land_vortex":
        waves = vortices.where((vortices.lon>-5) & (vortices.lon<5) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    elif vtype=="Coastal_vortex":
        waves = vortices.where((vortices.lon>-20) & (vortices.lon<-10) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    elif vtype=="Ocean_vortex":
        waves = vortices.where((vortices.lon>-30) & (vortices.lon<-20) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    
    del vortices

# Composite about MCS tracks. For paper sims (bottom 3), these are from simpleTrack outputs following Maybee et al, QJRMS (2025)
elif "mcs" in vtype:
    if sim=="n2560_RAL3p3":
        vortices=get_mcs_tracks(Path('/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data/simpleTrack/1000km2/n2560_RAL3p3'))
        mcs_min=2
    elif sim=="CTC_km4p4_RAL3P3":
        vortices=get_mcs_tracks(Path('/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data/simpleTrack/1000km2/CTC_RAL3p3'))
        mcs_min=2
    # these csv files span JASO
    elif sim=="n1280_GAL9":
        vortices=pd.read_csv("/gws/nopw/j04/kscale/USERS/bmaybee/simpleTrack_MCS_outputs/dyamond3_n1280_GAL9_ea-waf_MCS_tracks_rain_reformat.csv")
        #get_mcs_tracks(Path("/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data_reruns/simpleTrack/n1280_GAL9_v2"))
        mcs_min=4
    elif sim=="n2560_RAL3p3_tuned":
        vortices=pd.read_csv("/gws/nopw/j04/kscale/USERS/bmaybee/simpleTrack_MCS_outputs/dyamond3_n2560_RAL3p3_tuned_ea-waf_MCS_tracks_rain_reformat.csv")
        #vortices=get_mcs_tracks(Path("/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data_reruns/simpleTrack/n2560_RAL3p3_tuned"))
        mcs_min=2
    elif sim=="n1280_10km-CoMA9":
        vortices=pd.read_csv("/gws/nopw/j04/kscale/USERS/bmaybee/simpleTrack_MCS_outputs/dyamond3_n1280_10km-CoMA9_ea-waf_MCS_tracks_rain_reformat.csv")
        #vortices=get_mcs_tracks(Path("/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data_reruns/simpleTrack/n1280_CoMA9"))
        mcs_min=4
        
    vortices["time"]=pd.to_datetime(vortices.time)
    vortices=vortices[vortices.area>15000]
    ltimes=vortices["area"].groupby(vortices.storm_id).count()
    area_max=vortices["area"].groupby(vortices.storm_id).max()
    # apply quite strict MCS criteria to exclude small stuff
    vortices=vortices[(vortices.storm_id.isin(ltimes[ltimes>5].index)) & (vortices.storm_id.isin(vortices[vortices.rainmax>10].storm_id)) & 
                                    (vortices.storm_id.isin(vortices[vortices.rainvol*11.1**2 > 20000].storm_id)) & (vortices.storm_id.isin(area_max[area_max>40000].index))]
    vortices.index.name="record"
    vortices=xr.Dataset.from_dataframe(vortices.rename(columns={"clat":"lat","clon":"lon"}))
    
    hfact = 2
    vortices = vortices.where(vortices.time.dt.hour%(6/hfact)==0,drop=True)

    # regional crops
    if vtype=="Land_mcs":
        waves = vortices.where((vortices.lon>-5) & (vortices.lon<5) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    elif vtype=="Coastal_mcs":
        waves = vortices.where((vortices.lon>-20) & (vortices.lon<-10) & (vortices.lat>5) & (vortices.lat<15), drop=True)
    elif vtype=="Ocean_mcs":
        waves = vortices.where((vortices.lon>-30) & (vortices.lon<-20) & (vortices.lat>5) & (vortices.lat<15), drop=True)

# This is for sampling about a vortex/AEW and making composites of MCS characteristics.
if "mcs" in fields:
    if sim=="n2560_RAL3p3":
        mcs_data=get_mcs_tracks(Path('/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data/simpleTrack/1000km2/n2560_RAL3p3'))
    elif sim=="CTC_km4p4_RAL3P3":
        mcs_data=get_mcs_tracks(Path('/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data/simpleTrack/1000km2/CTC_RAL3p3'))
    elif sim=="n1280_GAL9":
        mcs_data=get_mcs_tracks(Path("/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data_reruns/simpleTrack/n1280_GAL9"))
    elif sim=="n2560_RAL3p3_tuned":
        mcs_data=get_mcs_tracks(Path("/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data_reruns/simpleTrack/n2560_RAL3p3_tuned"))
    elif sim=="n1280_10km-CoMA9":
        mcs_data=get_mcs_tracks(Path("/gws/nopw/j04/kscale/USERS/cscullio/DYAMOND3/data_reruns/simpleTrack/n1280_CoMA9"))


period=np.unique(waves.time)

if fields=="mcs_tracks":
    psize=20
    p=Pool(psize)
    fact=int(len(period)/20)
    part_composites=p.map(mcs_sampling,np.arange(psize))
    out=xr.concat(part_composites,dim="part")
    print(out)
    out["mcs_count"]=out["mcs_count"].sum(dim="part")
    out["aew_count"]=out["aew_count"].sum(dim="part")
    for field in list(out.data_vars)[:-2]:
        out[field]=out[field].sum(dim="part")/out.aew_count

    if vtype=="AEW":
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{plev}hPa_AEW-S_MCS_track_composites.nc")
    else:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{vtype}_MCS_track_composites.nc")

elif fields=="lossett":
    waves=waves.where((waves.lon>-20) & (waves.lon<25) & (waves.lat>5) & (waves.lat<15) & (waves.time.dt.month==9),drop=True) # centre in on S-track September AEWs
    period=np.unique(waves.time.values)[1:]

    if sim=="n2560_RAL3p3":
        sim2="n2560RAL3"
        nf1,nf2=8,271
    elif sim=="n1280_GAL9":
        sim2="n1280GAL9"
        nf1,nf2=15,263
    else:
        print("no data!")
    
    psize=10
    p=Pool(psize)
    fact=int(len(period)/(psize-1))
    part_composites=p.map(lossett_composites,np.arange(psize))
    out=xr.concat(part_composites,dim="part")

    count=0
    for p in [850,600,200]:
        field="deltaDl_%s"%p
        N=out[field+"_count"].sum(dim="part").values
        out[field]=out[field].sum(dim="part")/N
        count=max(count,np.max(N))
        out=out.drop_vars([field+"_count"])

    out.attrs["number_cores"]=count
    if vtype=="aew":
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_Sep_TRACK_{plev}hPa_AEW-S_energy_transfer_composites.nc")
    else:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_Sep_TRACK_{vtype}_energy_transfer_composites.nc")

elif fields=="thermodynamics":
    if vtype=="aew":
        waves=waves.where((waves.lon>-20) & (waves.lon<25) & (waves.lat>5) & (waves.lat<15) & 
                      (waves.time.dt.month.isin([7,8,9,10])),drop=True) # centre in on S-track AEWs, JASO
        
    field_vars_base=["t_925","t_600","q_925","q_850","q_600","tcw","thetaE_925","thetaE_600"]
    field_vars=field_vars_base.copy()
    for var in field_vars_base:
        if len(var.split("_"))==2:
            field_vars.append(var.split("_")[0]+"Anom_"+var.split("_")[1])
        else:
            field_vars.append(var.split("_")[0]+"Anom")
    field_vars=field_vars+["cape","cin"]
            

    psize=16
    p=Pool(psize)
    fact=int(len(period)/psize-1)
    part_composites=p.map(thermodynamics_composites,np.arange(psize))
    out=xr.concat(part_composites,dim="part")

    count=0
    for field in field_vars:
        N=out[field+"_count"].sum(dim="part").values
        out[field]=out[field].sum(dim="part")/N
        count=max(count,np.max(N))
        out=out.drop_vars([field+"_count"])

    out.attrs["number_cores"]=count
    if vtype=="aew":
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{plev}hPa_AEW-S_thermodynamics_composites.nc")
    elif "vortex" in vtype:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{vtype}_thermodynamics_composites.nc")
    elif "mcs" in vtype:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_{vtype}_thermodynamics_composites.nc")


elif fields=="dynamics":
    if vtype=="aew":
        waves=waves.where((waves.lon>-20) & (waves.lon<25) & (waves.lat>5) & (waves.lat<15) & 
                      (waves.time.dt.month.isin([7,8,9,10])),drop=True) # centre in on S-track AEWs, JASO
    field_vars=["u_850","v_850","w_850","vorticity_850","divergence_850","pv_850","Z_850",
                "u_600","v_600","w_600","vorticity_600","divergence_600","pv_600","Z_600",
                "w_200","massFlux_800","massFlux_600","massFlux_300"]

    psize=16
    p=Pool(psize)
    fact=int(len(period)/(psize-1))
    part_composites=p.map(dynamics_composites,np.arange(psize))
    out=xr.concat(part_composites,dim="part")

    count=0
    for field in field_vars:
        N=out[field+"_count"].sum(dim="part").values
        out[field]=out[field].sum(dim="part")/N
        count=max(count,np.max(N))
        out=out.drop_vars([field+"_count"])

    out.attrs["number_cores"]=count
    if vtype=="aew":
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{plev}hPa_AEW-S_dynamics_composites.nc")
    elif "vortex" in vtype:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{vtype}_dynamics_composites.nc")
    elif "mcs" in vtype:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_{vtype}_dynamics_composites.nc")



elif fields=="energetics":
    if vtype=="aew":
        waves=waves.where((waves.lon>-20) & (waves.lon<25) & (waves.lat>5) & (waves.lat<15) & 
                      (waves.time.dt.month.isin([7,8,9,10])),drop=True) # centre in on S-track AEWs
    field_vars=["precip","toa_lw","toa_sw","sfc_net_sw","sfc_net_lw","shfx","lhfx","T241_cover","T223_cover"]

    psize=16
    p=Pool(psize)
    fact=int(len(period)/(psize-1))
    part_composites=p.map(energy_composites,np.arange(psize))
    out=xr.concat(part_composites,dim="part")

    count=0
    for field in field_vars:
        N=out[field+"_count"].sum(dim="part").values
        out[field]=out[field].sum(dim="part")/N
        count=max(count,np.max(N))
        out=out.drop_vars([field+"_count"])

    out.attrs["number_cores"]=count
    if vtype=="aew":
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{plev}hPa_AEW-S_energetics_composites.nc")
    elif "vortex" in vtype:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_TRACK_{vtype}_energetics_composites.nc")
    elif "mcs" in vtype:
        out.to_netcdf(f"~/Huracan/Seed_vortices/Composites/DY3_{sim}_JASO_{vtype}_energetics_composites.nc")