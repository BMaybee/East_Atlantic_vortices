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
warnings.filterwarnings("ignore")

# Full DY3 period for putting nice time coords on AEW tracks
aew_period=pd.date_range("20200120 00:00","20210301 00:00",freq="6h")

# TRACK data reduced to 6 hourly and time coord often integer count since first timestep; function translates from real time
def get_tidx(tstamp):
    tstamp = pd.Timestamp(tstamp)
    return 1 + (tstamp - pd.Timestamp('20200120 00:00')).days * 4 + int(tstamp.hour/6)

def load_track_aews(file):
    waves = huracanpy.load(file, source="TRACK")
    waves = waves.hrcn.add_is_land()

    # Zoom in on summertime NATL basin
    waves["lon"] = ((waves.lon + 180) % 360) - 180
    waves = waves.where((waves.lon>-20) & (waves.lon<50) & (waves.lat>0) & (waves.lat<35), drop=True)
    waves["time"] = xr.apply_ufunc(lambda i : aew_period[i], waves.time.astype(int))
    waves = waves.where(waves.time.dt.month.isin([5,6,7,8,9,10]),drop=True)

    # Apply filters from Hodges & Thorncrof 2000 (>2 day lifetime, travel > 1000km)
    ltimes=waves.time.groupby(waves.track_id).count()
    waves=waves.where(waves.track_id.isin(ltimes[ltimes>8].track_id),drop=True)
    
    waves["distances"]=waves.hrcn.get_distance()
    prop_dists=waves.distances.groupby(waves.track_id).sum()
    waves=waves.where(waves.track_id.isin(prop_dists.track_id[prop_dists>1e6]),drop=True)
    return waves


def load_file(date,var_name,sim="n1280_GAL9",relon=True,p=slice(None,None),stream="c",var_idx=0):
    date_str="%04d%02d%02d"%(date.year,date.month,date.day)
    tidx=int(date.hour/12)*12

    if sim=="CTC_km4p4_RAL3P3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/10km-GAL9-nest/CTC_km4p4_RAL3P3/field.pp/apver{}.pp/CTC_km4p4_RAL3P3.n1280_GAL9_nest.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[var_idx]).sel(latitude=slice(-5,25))
    elif sim=="n2560_RAL3p3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/5km-RAL3/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[var_idx]).sel(latitude=slice(-5,25))
    elif sim=="n1280_GAL9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-GAL9/glm/field.pp/apver{}.pp/glm.n1280_GAL9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[var_idx]).sel(latitude=slice(-5,25))
    elif sim=="n2560_RAL3p3_tuned":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/5km-RAL3p3-tuned/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3_tuned.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[var_idx]).sel(latitude=slice(0,25))
    elif sim=="n1280_10km-CoMA9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-CoMA9/glm/field.pp/apver{}.pp/glm.n1280_CoMA9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[var_idx]).sel(latitude=slice(-5,25))

    if stream=="c" or stream=="d":
        ds = ds.sel(pressure=p)
    if relon:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-45,15)) # TEMP TEMP - reduced from -55-25
    return ds


def haversine(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance in kilometers between two points 
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians 
    lon1, lat1, lon2, lat2 = map(np.deg2rad, [lon1, lat1, lon2, lat2])

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.asin(np.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers. Use 3956 for miles. Determines return value units.
    return c * r


# Function to look up whether there is a tracked AEW tough within the contour area of a seed vortex
def identify_aew(idx):

    def aew_match(row,waves_t,plev):
        clon,clat=row.lon,row.lat
        lonw,latw=row.vorticity_vertavg_lonwidth,row.vorticity_vertavg_latwidth
        wave_no=waves_t.where((waves_t.lon>clon-lonw/2) & (waves_t.lon<clon+lonw/2) & (waves_t.lat>clat-latw/2) & (waves_t.lat<clat+latw/2),drop=True)
        if len(wave_no.record)==1:
            row[f"aew_{plev}hPa"]=int(wave_no.track_id)
        elif len(wave_no.record)>1:
            dist=10e20
            for r in wave_no.record:
                lon,lat=wave_no.lon.sel(record=r),wave_no.lat.sel(record=r)
                d=haversine(lon,lat,clon,clat)
                if d<dist:
                    dist=d
                    wave=int(wave_no.track_id.sel(record=r))
            row[f"aew_{plev}hPa"]=wave
        else:
            row[f"aew_{plev}hPa"]=np.nan

        return row[f"aew_{plev}hPa"]
    
    period_seg=period[idx*fact:(idx+1)*fact]

    tab=[]
    for tstamp in period_seg:
        print(tstamp)
        df=vortices[vortices.time==tstamp]
        aew600_T=aew600.where(aew600.time==tstamp,drop=True)
        aew850_T=aew850.where(aew850.time==tstamp,drop=True)

        df600=df.apply(aew_match,args=(aew600_T,600,),axis=1)
        df850=df.apply(aew_match,args=(aew850_T,850,),axis=1)
        df["aew_600hPa"]=df600
        df["aew_850hPa"]=df850
        tab.append(df)

    return pd.concat(tab)


# Calculate native grid vorticity variance measures within contour footprint
# Not used in paper
def vorticity_variance(idx):

    def get_fprint_var(row):
        clon,clat=row.lon,row.lat
        lonw,latw,t=row.vorticity_vertavg_lonwidth,row.vorticity_vertavg_latwidth,row.time
        try:
            fprint_vorticity=natvor.isel(time=get_tidx(t)).sel(lon=slice(clon-lonw/2,clon+lonw/2),lat=slice(clat-latw/2,clat+latw/2))
        except:
            fprint_vorticity=natvor.sel(time=t,lon=slice(clon-lonw/2,clon+lonw/2),lat=slice(clat-latw/2,clat+latw/2))

        
        try:
            row[f"vertavg_vorticity_std"]=float(fprint_vorticity.std())
        except:
            return
        fprint_dels=mpcalc.lat_lon_grid_deltas(fprint_vorticity.lon,fprint_vorticity.lat)
        enstrophy=fprint_vorticity[:-1,:-1] * fprint_dels[0][:-1,:].magnitude * fprint_dels[1][:,:-1].magnitude
        row[f"vertavg_enstrophy"] = np.trapz(np.trapz(enstrophy.values,axis=1),axis=0)
        try:
            fprint_vorticity=natvor.isel(time=get_tidx(t)).sel(lon=slice(clon-2.5,clon+2.5),lat=slice(clat-2.5,clat+2.5))
        except:
            fprint_vorticity=natvor.sel(time=t,lon=slice(clon-2.5,clon+2.5),lat=slice(clat-2.5,clat+2.5))
        fprint_dels=mpcalc.lat_lon_grid_deltas(fprint_vorticity.lon,fprint_vorticity.lat)
        enstrophy=fprint_vorticity[:-1,:-1] * fprint_dels[0][:-1,:].magnitude * fprint_dels[1][:,:-1].magnitude
        row[f"vertavg_5deg_enstrophy"] = np.trapz(np.trapz(enstrophy.values,axis=1),axis=0)
        #except:
        #    row[f"vertavg_vorticity_std"]=np.nan
        #    row[f"vertavg_enstrophy"]=np.nan

        return row

    period_seg=period[idx*fact:(idx+1)*fact]
    if sim != "n2560_RAL3p3_tuned":
        if sim=="n1280_GAL9":
            natvor_path=f"/gws/nopw/j04/kscale/USERS/kihodges/glm.n1280_GAL9_v2/dyamond3_glm.n1280_GAL9_v2_vor_vertavg.nc"
        if sim=="n1280_10km-CoMA9":
            natvor_path=f"/gws/nopw/j04/kscale/USERS/kihodges/glm.10km-CoMA9/TEMP/dyamond3_{sim}_vor_vertavg.nc"
        natvor=xr.open_dataset(natvor_path)["var"].sel(lat=slice(0,25),level=1)#.sel(lon=slice(315,360))
        natvor=natvor.assign_coords(lon=(((natvor.lon + 180) % 360) - 180)).sortby("lon").sel(lon=slice(-45,15))

    tab=[]
    j=0
    for tstamp in period_seg:
        print(tstamp)
        if sim=="n2560_RAL3p3_tuned":
            tstampProx=tstamp-pd.Timedelta(6,"h")
            if tstampProx.hour==0 or tstampProx.hour==12 or j==0:
                u=load_file(tstampProx,"x_wind",p=slice(850,600),sim=sim,stream="c").compute()
                v=load_file(tstampProx,"y_wind",p=slice(850,600),sim=sim,stream="c").compute()
                natvor=mpcalc.vorticity(u,v).metpy.dequantify().mean(dim="pressure")
                natvor=natvor.rename({"longitude":"lon","latitude":"lat"})
                j+=1
        df=vortices[vortices.time==tstamp]
        dfT=df.apply(get_fprint_var,axis=1)
        tab.append(dfT)

    return pd.concat(tab)

# Vortex-relative info about the AEJ. Not used in paper
def jet_metrics(idx):

    def get_jet(row,aej):
        aej_loc=aej.sel(longitude=slice(row["lon"]-2,row["lon"]+2)).sel(time=row["time"],method="nearest"
                                                                       ).mean(dim="longitude").values
        row["aej_max"]=np.nanmin(aej_loc)
        row["aej_lat"]=aej.latitude.values[np.unravel_index(np.argmin(aej_loc),aej_loc.shape)[0]]

        return row

    period_seg=period[idx*fact:(idx+1)*fact]
    if period_seg.iloc[0].dayofyear==pd.Timestamp("2020-06-01").dayofyear:
        period_seg=pd.date_range("2020-05-31",period_seg.iloc[-1],freq="d")
    else:
        period_seg=pd.date_range(period_seg.iloc[0],period_seg.iloc[-1],freq="d")

    tab=[]
    for date in period_seg:
        df=vortices[(vortices.time - pd.Timedelta(3,"h")).dt.dayofyear==date.dayofyear]
        print(date)
        dfT=df[(df.time.dt.hour>0) & (df.time.dt.hour<=12)]
        if len(dfT)>0:
            u600=load_file(date,"x_wind",sim=sim,p=600,stream="c")
            dfT=dfT.apply(get_jet,args=(u600,),axis=1)
            tab.append(dfT)

        dfT=pd.concat([df[df.time.dt.hour>12],df[df.time.dt.hour==0]])
        if len(dfT)>0:
            u600=load_file(date+pd.Timedelta(12,"h"),"x_wind",sim=sim,p=600,stream="c").sel(latitude=slice(5,20))
            dfT=dfT.apply(get_jet,args=(u600,),axis=1)
            tab.append(dfT)        

    return pd.concat(tab)

# Sampling of mean TCW and cloud fractions over vortex contour areas
def twoD_field_sampling(idx):
    def get_area_means(row):
        clon,clat=row.lon,row.lat
        lonw,latw=row.vorticity_vertavg_lonwidth,row.vorticity_vertavg_latwidth
        row["tcw"]=float(tcw.sel(time=tstamp,latitude=slice(clat-latw/2,clat+latw/2),longitude=slice(clon-lonw/2,clon+lonw/2)).mean())
        row["high_cloud_frac"]=float(high_cloud.sel(time=tstampCloud,latitude=slice(clat-latw/2,clat+latw/2),longitude=slice(clon-lonw/2,clon+lonw/2)).mean())
        row["med_cloud_frac"]=float(medium_cloud.sel(time=tstampCloud,latitude=slice(clat-latw/2,clat+latw/2),longitude=slice(clon-lonw/2,clon+lonw/2)).mean())
        row["low_cloud_frac"]=float(low_cloud.sel(time=tstampCloud,latitude=slice(clat-latw/2,clat+latw/2),longitude=slice(clon-lonw/2,clon+lonw/2)).mean())
        return row

    period_seg=period[idx*fact:(idx+1)*fact]

    tab=[]
    j=0
    for tstamp in period_seg:
        df=vortices[vortices.time==tstamp]
        tstampProx=tstamp-pd.Timedelta(6,"h")
        tstampCloud=tstamp-pd.Timedelta(30,"m")
        
        if tstampProx.hour==0 or tstampProx.hour==12 or j==0:
            tcw=load_file(tstampProx,"m01s30i461",sim=sim,stream="b").compute()
            # var_idx ensures using hourly mean values rather than instantaneous
            high_cloud=load_file(tstampCloud,"high_type_cloud_area_fraction",sim=sim,stream="b",var_idx=1).compute()
            medium_cloud=load_file(tstampCloud,"medium_type_cloud_area_fraction",sim=sim,stream="b",var_idx=1).compute()
            low_cloud=load_file(tstampCloud,"low_type_cloud_area_fraction",sim=sim,stream="b",var_idx=1).compute()
            j+=1
        df=df.apply(get_area_means,axis=1)
        tab.append(df)

    return pd.concat(tab)



parser=argparse.ArgumentParser()
parser.add_argument("-u", "--update")
parser.add_argument("-s", "--sim", required=False, default='n2560_RAL3p3')
args = parser.parse_args()

update=args.update
sim=args.sim

vortices=pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
vortices["time"]=pd.to_datetime(vortices.time)
period=pd.unique(vortices.time)

if update=="jet":
    fact=int(len(vortices)/10)
    psize=10
    p=Pool(psize)
    out=p.map(jet_metrics,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)

elif update=="aews":
    aew600=load_track_aews(f"/gws/ssde/j25b/cmip6_track/DYAMOND3/EW/DYAMOND3_{sim}_vor600_T63/tr_trs_pos.gz")
    aew850=load_track_aews(f"/gws/ssde/j25b/cmip6_track/DYAMOND3/EW/DYAMOND3_{sim}_vor850_T63/tr_trs_pos.gz")

    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(identify_aew,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)

elif update=="vorticity_variance":
    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(vorticity_variance,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vorticesVORT_VAR.csv",index=False)

elif update=="fields2d":
    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(twoD_field_sampling,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)