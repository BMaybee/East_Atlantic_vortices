import huracanpy
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import pandas as pd
import glob
from scipy import stats
from dynamics import *
import iris
import cartopy.crs as ccrs
import metpy.calc as mpcalc
import cartopy.geodesic as cgeo
from metpy.units import units
from scipy.ndimage import label
from multiprocessing import Pool
import warnings
import argparse
import calendar
import sys
warnings.filterwarnings("ignore")


# TRACK data reduced to 6 hourly and time coord often integer count since first timestep; function translates from real time
def get_tidx(tstamp):
    tstamp = pd.Timestamp(tstamp)
    return 1 + (tstamp - pd.Timestamp('20200120 00:00')).days * 4 + int(tstamp.hour/6)

def get_distmat(a, index):
    i,j = np.indices(a.shape, sparse=True)
    return np.sqrt((i-index[0])**2 + (j-index[1])**2)

# load native pp files - not healpix
def load_file(date,var_name,sim="n2560_RAL3p3_tuned",relon=True,p=slice(None,None),stream="c"):
    date_str="%04d%02d%02d"%(date.year,date.month,date.day)
    tidx=int(date.hour/12)*12

    if sim=="CTC_km4p4_RAL3P3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/10km-GAL9-nest/CTC_km4p4_RAL3P3/field.pp/apver{}.pp/CTC_km4p4_RAL3P3.n1280_GAL9_nest.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))
    elif sim=="n2560_RAL3p3":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_data/5km-RAL3/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3.apver{}_{}T{:02d}.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))
    elif sim=="n2560_RAL3p3_tuned":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/5km-RAL3p3-tuned/glm/field.pp/apver{}.pp/glm.n2560_RAL3p3_tuned.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))
    elif sim=="n1280_10km-CoMA9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-CoMA9/glm/field.pp/apver{}.pp/glm.n1280_CoMA9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))
    elif sim=="n1280_GAL9":
        ds = xr.DataArray.from_iris(iris.load("/gws/nopw/j04/kscale/DYAMOND3_reruns/10km-GAL9/glm/field.pp/apver{}.pp/glm.n1280_GAL9_v2.apver{}_{}T{:02d}00Z.pp".format(
                            stream,stream,date_str,tidx), var_name)[0]).sel(latitude=slice(-5,25))

    if stream=="c" or stream=="d":
        ds=ds.sel(pressure=p)
        
    if relon:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude").sel(longitude=slice(-55,25))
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


# Calculate vortex tilt from rescaled geometry. Not used in paper.
# Horizontal scale: T63 vortex width ; vertical scale: height of standard atmosphere
def get_tilts(row,p_b,p_t):
    lat_b, lon_b, lat_t, lon_t = row[f"vorticity_{p_b}hPa_lat"], row[f"vorticity_{p_b}hPa_lon"], row[f"vorticity_{p_t}hPa_lat"], row[f"vorticity_{p_t}hPa_lon"]
    latW, lonW = row["vorticity_vertavg_latwidth"], row["vorticity_vertavg_lonwidth"]
    clat, clon = row["lat"], row["lon"]
    
    dx = haversine(lon_b,lat_b,lon_t,lat_b)
    dx_scale = haversine(clon,clat,clon-lonW/2,clat)
    dx=dx/dx_scale
    if lon_t>lon_b:
        sgn_x=1
    else:
        sgn_x=-1
    
    dy = haversine(lon_b,lat_b,lon_b,lat_t)
    dy_scale = haversine(clon,clat,clon,clat-latW/2)
    dy=dy/dy_scale
    if lat_t>lat_b:
        sgn_y=1
    else:
        sgn_y=-1
    
    diag = haversine(lon_b,lat_b,lon_t,lat_t)
    diag_scale = haversine(clon,clat,clon-lonW/2,clat-latW/2)
    diag=diag/diag_scale
    
    dZ=(mpcalc.pressure_to_height_std(p_b*units("hPa")) - mpcalc.pressure_to_height_std(p_t*units("hPa"))).magnitude
    dZ_scale=(mpcalc.pressure_to_height_std(1000*units("hPa")) - mpcalc.pressure_to_height_std(600*units("hPa"))).magnitude
    dZ=dZ/dZ_scale
    
    row[f"tilt_lon_p_{p_b}-{p_t}"]=sgn_x*np.rad2deg(np.arctan(dx/dZ))
    row[f"tilt_lat_p_{p_b}-{p_t}"]=sgn_y*np.rad2deg(np.arctan(dy/dZ))
    row[f"tilt_geo_p_{p_b}-{p_t}"]=np.rad2deg(np.arctan(diag/dZ))

    rowEvolve=vortices.where((vortices.time==(row.time+pd.Timedelta(6,"h"))) & (vortices.track_id==row.track_id),drop=True)
    if len(rowEvolve.record)>0:
        lat,lon=float(rowEvolve.lat),float(rowEvolve.lon)
        corr=0
    else:
        rowEvolve=vortices.where((vortices.time==(row.time-pd.Timedelta(6,"h"))) & (vortices.track_id==row.track_id),drop=True)
        if len(rowEvolve.record)==0:
            row[f"tilt_prop_p_{p_b}-{p_t}"]=np.nan
            row[f"tilt_propT_p_{p_b}-{p_t}"]=np.nan
            return row
            
        else:
            lat,lon=float(rowEvolve.lat),float(rowEvolve.lon)
        corr=180
    geo=cgeo.Geodesic()
    # Flip sign such that W'ward positive. Corr factor ensures looking down W'ward line for reversal case 
    theta=-1*cgeo.Geodesic.inverse(geo,np.array((row.lon,row.lat)),np.array((lon,lat)))[0,1]+corr    
    # Relevant projection angle is displacement from x axis, not azimuth from y, so get complement angle 
    theta=np.deg2rad(90-theta)
    
    dx_p,dy_p = dx * np.cos(theta) + dy * np.sin(theta), -dx * np.sin(theta) + dy * np.cos(theta)
    if lon_b * np.cos(theta) + lat_b * np.sin(theta) > lon_t * np.cos(theta) + lat_t * np.sin(theta):
        sgn_xp=-1
    else:
        sgn_xp=1
    
    if -lon_b * np.sin(theta) + lat_b * np.cos(theta) > -lon_t * np.sin(theta) + lat_t * np.cos(theta):
        sgn_yp=-1
    else:
        sgn_yp=1
        
    row[f"tilt_prop_p_{p_b}-{p_t}"]=sgn_xp*np.rad2deg(np.arctan(dx_p/dZ))
    row[f"tilt_propT_p_{p_b}-{p_t}"]=sgn_yp*np.rad2deg(np.arctan(dy_p/dZ))

    return row
    

def tilt_update(idx):
    fact=int(np.round(len(tab)/psize))
    df=tab.iloc[idx*fact:(idx+1)*fact,:]
    print(idx,len(df))
    df=pd.concat([df.time,df.where(df.iloc[:,1:]<1e20).drop("time",axis=1)],axis=1)

    df=df.apply(get_tilts,args=(850,600),axis=1)
    df=df.apply(get_tilts,args=(850,200),axis=1)
    df=df.apply(get_tilts,args=(700,500),axis=1)
    return df

    
def get_table(idx):
    def get_distmat(a, index):
        i,j = np.indices(a.shape, sparse=True)
        return np.sqrt((i-index[0])**2 + (j-index[1])**2)

    #### Load Kevin's files underpinning TRACK dataset. We will use these to obtain vortex footprints ####
    # native grid vorticity
    if sim=="n2560_RAL3p3":
        natvor_path=f"/gws/ssde/j25b/cmip6_track/DYAMOND3/{sim}/{fpath}_vor850.nc"
        t63vor_path=f"/gws/ssde/j25b/cmip6_track/DYAMOND3/{sim}/{fpath}_vor_vertavg_T63filt.nc"
    elif sim=="CTC_km4p4_RAL3P3":
        natvor_path=f"/gws/ssde/j25b/cmip6_track/DYAMOND3/{sim}/{fpath}_vor850.nc"
        t63vor_path=f"/gws/ssde/j25b/cmip6_track/DYAMOND3/{sim}/{fpath}_vor_vertavg_T63filt_T63.nc"        
    elif sim=="n1280_GAL9":
        natvor_path="/gws/nopw/j04/kscale/USERS/kihodges/glm.n1280_GAL9_v2/dyamond3_glm.n1280_GAL9_v2_vor850.nc"
        t63vor_path="/gws/nopw/j04/kscale/USERS/kihodges/glm.n1280_GAL9_v2/dyamond3_glm.n1280_GAL9_v2_vor_vertavg_T63filt.nc"
    elif sim=="n1280_10km-CoMA9":
        natvor_path="/gws/nopw/j04/kscale/USERS/kihodges/glm.10km-CoMA9/TEMP/dyamond3_n1280_10km-CoMA9_vor850.nc"
        t63vor_path="/gws/nopw/j04/kscale/USERS/kihodges/glm.10km-CoMA9/TEMP/dyamond3_n1280_10km-CoMA9_vor_vertavg_T63filt.nc"
    elif sim=="n2560_RAL3p3_tuned":
        natvor_path="/gws/ssde/j25b/huracan/data/bmaybee/dyamond3_TRACK/dyamond3_glm.n2560_RAL3p3_tuned_vor850.nc"
        t63vor_path="/gws/ssde/j25b/huracan/data/bmaybee/dyamond3_TRACK/dyamond3_glm.n2560_RAL3p3_tuned_vor_vertavg_T63filt.nc"
        
    vor850=xr.open_dataset(natvor_path)["var"].sel(lat=slice(0,25),level=1)
    vor850=vor850.assign_coords(lon=(((vor850.lon + 180) % 360) - 180)).sortby("lon").sel(lon=slice(-45,15))
    
    # T63 filtered average vorticity (used by TRACK)
    vorT63=xr.open_dataset(t63vor_path)["var"].sel(lat=slice(0,25),level=1)
    vorT63=vorT63.assign_coords(lon=(((vorT63.lon + 180) % 360) - 180)).sortby("lon").sel(lon=slice(-45,15))
    
    tab = []
    # fact here requires use of a size-10 parallelisation Pool
    fact=int(np.round(len(period)/9))

    for tstamp in period[idx*fact:(idx+1)*fact]:
        print(tstamp)
        df=vortices.where(vortices.time==tstamp,drop=True).to_dataframe()
        try:
            vorT63_t=vorT63.sel(time=get_tidx(tstamp))
        except:
            vorT63_t=vorT63[get_tidx(tstamp)-1]
        vor850_t=vor850.sel(time=get_tidx(tstamp))
        
        vorT63_t=vorT63_t.where(vorT63_t>5e-6).fillna(0) # threshold used for maxima in TRACK algorithm - apply as spatial masking on T63 fields
        lab=label(vorT63_t.values)
        lab=lab[0]
    
        dist_arrs,fails=[],[]
        for i in range(len(df)): # for each vortex, make an array of index distance to point
            Vlat,Vlon=df.lat.iloc[i],df.lon.iloc[i]
            eta=float(vorT63_t.sel(lat=Vlat,lon=Vlon,method="nearest"))
            if eta!=0:
                pos=np.where(vorT63_t.values==eta)
            else:
                # A few cases put vortex centre on a sub-threshold vorticity cell. For now, remove these cases from dataset
                fails.append(i)
                continue

            try:
                dists=get_distmat(vorT63_t.values,pos)
                dist_arrs.append(np.where(lab==lab[pos],dists,np.nan))
            except:
                fails.append(i)
                continue
        df=df.drop(fails)

        if len(dist_arrs)==0:
            print("fail")
            continue
        # Aim: stack distance arrays, then use argmin to find which vortex has smallest distance
        stack=np.stack(dist_arrs,axis=2) 
        # Problem: argmin gives 0 for all-NaN rows. But we have a vortex at 0! To isolate, fill NaNs and add spurious smaller values to extend axis length
        stack=np.nan_to_num(stack,copy=False,nan=1e30) # 
        stack=np.concatenate((stack,1e29*np.ones(stack.shape)),axis=2)
        stack=np.argmin(stack,axis=2)

        tstamp=pd.Timestamp(tstamp)
    
        vortex_areas,vortex_vor850,lat_width,lon_width=[],[],[],[]
        for i in range(len(df)):
            vorT63_tred=vorT63_t.where(stack==i).dropna("lon",how="all").dropna("lat",how="all")
            minlat,maxlat=vorT63_tred.lat.min(),vorT63_tred.lat.max()
            minlon,maxlon=vorT63_tred.lon.min(),vorT63_tred.lon.max()
            lat_width.append(float(maxlat-minlat))
            lon_width.append(float(maxlon-minlon))
            vor850_zoom=vor850_t.where(vor850_t>5e-6).sel(lat=slice(minlat,maxlat),lon=slice(minlon,maxlon)).values
            vortex_areas.append(grid_area*vor850_zoom[~np.isnan(vor850_zoom)].size)
            vortex_vor850.append(np.nanmean(vor850_zoom))
        df["vorticity_850hPa_area"]=vortex_areas
        df["vorticity_850hPa_meanvor"]=vortex_vor850
        df["vorticity_vertavg_latwidth"]=lat_width
        df["vorticity_vertavg_lonwidth"]=lon_width
    
        df=df.apply(get_tilts,args=(850,600),axis=1)
        df=df.apply(get_tilts,args=(850,200),axis=1)
        df=df.apply(get_tilts,args=(700,500),axis=1)
    
        tab.append(df)

    try:
        tab=pd.concat(tab)
    except: # if the period division factor is modulo 0, the final sample is empty and throws an error here
        return
    tab.insert(0,"tstamp",tab.time)
    tab.insert(1,"id",tab.track_id)
    tab["time"]=tab["time"].apply(get_tidx)
    tab=tab.rename(columns={"time":"time_idx","tstamp":"time","track_id":"DROP","id":"track_id"})
    return tab.drop("DROP",axis=1)
    
# Get Hart phase space thermal wind parameters (not asymmetry B)
def phase_space_params(idx):
    def calc_warm_core_params(row,Z,ln_p,radius=500):
        dists = xr.apply_ufunc(haversine,Z.longitude,Z.latitude,row.lon,row.lat)
        Z_in_radius = Z.where(dists<=radius).values
        
        delta_Z = np.zeros(len(ln_p))
        for p_ix in range(len(ln_p)):
            Zmax = np.nanmax(Z_in_radius[p_ix,:,:])
            Zmin = np.nanmin(Z_in_radius[p_ix,:,:])
            delta_Z[p_ix] = Zmax-Zmin
    
        return np.gradient(delta_Z,ln_p,axis=0)[0]

    # factor assumes a size 16 parallelisation Pool
    fact=int(len(period)/15)
    update=[]
    counter=0
    for tstamp in period[idx*fact:(idx+1)*fact]:
        print(tstamp)
        tstamp=pd.Timestamp(tstamp)
        df=tab[tab.time==tstamp]

        if counter==0 or (tstamp.hour)%12==0:
            Z=load_file(tstamp-pd.Timedelta(3,"h"),"geopotential_height",p=[300,600,900],sim=sim,stream="d").compute()
            if counter==0:
                log_p=np.log(Z.pressure)
                counter=1
            lons,lats=np.arange(-55,55.25,0.25),np.arange(-5,35.25,0.25)
            Z=Z.interp(longitude=lons).interp(latitude=lats)
            
        try:
            Zt=Z.sel(time=tstamp)
        except:
            Z=load_file(tstamp-pd.Timedelta(3,"h"),"geopotential_height",p=[300,600,900],sim=sim,stream="d").compute()
            Z=Z.interp(longitude=lons).interp(latitude=lats)
            Zt=Z.sel(time=tstamp)
            
        df["-VTl"]=df.apply(calc_warm_core_params,args=(Zt.sel(pressure=[900,600]),log_p.sel(pressure=[900,600]),),axis=1)
        df["-VTu"]=df.apply(calc_warm_core_params,args=(Zt.sel(pressure=[600,300]),log_p.sel(pressure=[600,300]),),axis=1)
        update.append(df)

    try:
        return pd.concat(update)
    except:
        return
        

def get_circulations(idx):
    
    R_E=6378e3 # radius of earth in m
    def contour_integral(contour_vector,X_C,Y_C,Cx=None,Cy=None):
        # Function designed to integrate around contour which is the boundaries of array. Contour vector MUST BE SPECIFIED. 
        # Reduce size if required:
        if Cx is not None and Cy is not None:
            X_C=X_C.sel(longitude=Cx,latitude=Cy)
            Y_C=Y_C.sel(longitude=Cx,latitude=Cy)
        X_C=X_C.assign_coords(longitude=np.deg2rad(X_C.longitude),latitude=np.deg2rad(X_C.latitude))
        Y_C=Y_C.assign_coords(longitude=np.deg2rad(Y_C.longitude),latitude=np.deg2rad(Y_C.latitude))

        # follow contour anticlockwise; cosine factors from longitudinal integration measure
        if contour_vector=="tangent":
            # integration measure is contour's tangent vector, d\mathbf{\ell}
            contour_int = R_E * (    (X_C.isel(latitude=0)*np.cos(X_C.latitude[0])).integrate("longitude") + Y_C.isel(longitude=-1).integrate("latitude") - 
                              (X_C.isel(latitude=-1)*np.cos(X_C.latitude[-1])).integrate("longitude") - Y_C.isel(longitude=0).integrate("latitude")    )
        elif contour_vector=="normal":
            # integration measure is contour's normal vector, \hat{n} d\ell
            contour_int = R_E * (  - (Y_C.isel(latitude=0)*np.cos(Y_C.latitude[0])).integrate("longitude") + X_C.isel(longitude=-1).integrate("latitude") + 
                                  (Y_C.isel(latitude=-1)*np.cos(Y_C.latitude[-1])).integrate("longitude") - X_C.isel(longitude=0).integrate("latitude")    )
        
        return contour_int


    def area_integral(S_C,Cx=None,Cy=None,area=False):
        # Function designed to integrate scalar S_C over area element bounded by contour which is the boundaries of array. Reduce size if required.
        if Cx is not None and Cy is not None:
            S_C=S_C.sel(longitude=Cx,latitude=Cy)
        # If just want contour area change scalar field to ones
        if area:
            S_C.values=np.ones(S_C.shape)
        S_C=S_C.assign_coords(longitude=np.deg2rad(S_C.longitude),latitude=np.deg2rad(S_C.latitude))

        # Note cosine factor broadcasting requires arrays of the form (pressure, LATITUTDE, longitude)
        area_int= R_E**2 * (  S_C * np.cos(S_C.latitude.values)[None,:,None] ).integrate("longitude").integrate("latitude")
        
        return area_int

    def contour_mean(S_C,Cx=None,Cy=None):
        # Function designed to calculate mean of scalar S_C on a contour which is the boundaries of array. Reduce size if required.
        if Cx is not None and Cy is not None:
            S_C=S_C.sel(longitude=Cx,latitude=Cy)
        # This next line is a tad dense; join together all of the array edges into a 1D array per pressure-level; pressure on axis 0 so join with hstack.
        # n.b. data array must be max 3D
        contour_vals=np.hstack([S_C.isel({coord:i}).values for coord in ["latitude","longitude"]
                                                            for i in [0,-1]])
        return np.nanmean(contour_vals,axis=1)

    period_seg=period[idx*fact:(idx+1)*fact]
    if len(period_seg)==0:
        sys.exit()
    out_ds=[]
    for k, tstamp in enumerate(period_seg):
        tstamp=pd.Timestamp(tstamp)
        print(tstamp)
        # need to have three velocity files in memory at any one tstamp to enable calculation of d\Gamma / dt. This setup minimise new file loads (slow)
        if k==0:
            u_m1=load_file(tstamp-pd.Timedelta(9,"h"),"x_wind",sim=sim,p=slice(100,950)).sel(time=tstamp-pd.Timedelta(6,"h")).compute()
            v_m1=load_file(tstamp-pd.Timedelta(9,"h"),"y_wind",sim=sim,p=slice(100,950)).sel(time=tstamp-pd.Timedelta(6,"h")).compute()
            u=load_file(tstamp-pd.Timedelta(3,"h"),"x_wind",sim=sim,p=slice(100,950)).sel(time=tstamp).compute()
            v=load_file(tstamp-pd.Timedelta(3,"h"),"y_wind",sim=sim,p=slice(100,950)).sel(time=tstamp).compute()
            u_p1=load_file(tstamp+pd.Timedelta(3,"h"),"x_wind",sim=sim,p=slice(100,950)).sel(time=tstamp+pd.Timedelta(6,"h")).compute()
            v_p1=load_file(tstamp+pd.Timedelta(3,"h"),"y_wind",sim=sim,p=slice(100,950)).sel(time=tstamp+pd.Timedelta(6,"h")).compute()
        else:
            u_m1=u
            v_m1=v
            u=u_p1
            v=v_p1
            u_p1=load_file(tstamp+pd.Timedelta(3,"h"),"x_wind",sim=sim,p=slice(100,950)).sel(time=tstamp+pd.Timedelta(6,"h")).compute()
            v_p1=load_file(tstamp+pd.Timedelta(3,"h"),"y_wind",sim=sim,p=slice(100,950)).sel(time=tstamp+pd.Timedelta(6,"h")).compute()

        vortices=tab[tab.time==pd.Timestamp(tstamp)]
        if len(vortices)==0:
              continue
        w=load_file(tstamp-pd.Timedelta(3,"h"),"upward_air_velocity",sim=sim,p=slice(100,950)).sel(time=tstamp)
        w=w.interp(longitude=u.longitude,latitude=u.latitude)
        
        q=load_file(tstamp-pd.Timedelta(3,"h"),"specific_humidity",sim=sim,p=slice(100,950)).sel(time=tstamp)
        mr=mpcalc.mixing_ratio_from_specific_humidity(q)
        T=load_file(tstamp-pd.Timedelta(3,"h"),"air_temperature",sim=sim,stream="d",p=slice(100,950)).sel(time=tstamp)
        # different native UM grid
        T=T.interp(longitude=u.longitude,latitude=u.latitude)
        
        omega=mpcalc.vertical_velocity_pressure(w, w.pressure.values[:,None,None] * units("hPa") , T, mixing_ratio=mr).metpy.dequantify()
        mass_flux=w*mpcalc.density(w.pressure.values[:,None,None] * units("hPa"), T, mr).metpy.dequantify()

        du_dt = xr.concat([u_m1,u,u_p1],dim="time").differentiate("time",datetime_unit="s").isel(time=1)
        dv_dt = xr.concat([v_m1,v,v_p1],dim="time").differentiate("time",datetime_unit="s").isel(time=1)
        eta = mpcalc.absolute_vorticity(u,v).metpy.dequantify()
        div = mpcalc.divergence(u,v).metpy.dequantify()

        # factor for units (hPa)
        du_dp = 1/100 * u.differentiate("pressure")
        dv_dp = 1/100 * v.differentiate("pressure")
        omega_du_dp = omega * du_dp
        omega_dv_dp = omega * dv_dp
        
        prof_dict={}
        for i in range(len(vortices)):
            vortex = vortices.iloc[i]
            C_width = min(vortex["vorticity_vertavg_lonwidth"],vortex["vorticity_vertavg_latwidth"])
            if C_width==0:
                C_width=3.96 # 2 T63 grid cells
            vlat,vlon = vortex["lat"], vortex["lon"]
        
            Cx_min, Cx_max, Cy_min, Cy_max = vlon - C_width/2, vlon + C_width/2, vlat - C_width/2, vlat + C_width/2

            eta_C = eta.sel(longitude=slice(Cx_min,Cx_max),latitude=slice(Cy_min,Cy_max))
            u_C = u.sel(longitude=slice(Cx_min,Cx_max),latitude=slice(Cy_min,Cy_max))
            v_C = v.sel(longitude=slice(Cx_min,Cx_max),latitude=slice(Cy_min,Cy_max))
            area = area_integral(u_C,area=True).values

            circ = contour_integral("tangent",u_C,v_C).values
            M = area_integral(mass_flux,slice(Cx_min,Cx_max),slice(Cy_min,Cy_max)).values

            # Tendency terms
            dcirc_dt = contour_integral("tangent",du_dt,dv_dt,slice(Cx_min,Cx_max),slice(Cy_min,Cy_max)).values
            # To get stretching and advection terms, need to split eta into mean and perturbation components (Davis and Gallarneau, JAS, 2009)
            etabar_C = contour_mean(eta_C)
            etap_C = eta_C - etabar_C[:,None,None]

            dcirc_accum = -1 * contour_integral("normal", eta_C * u_C , eta_C * v_C).values # in principle, this term should equal dcirc_stretch + dcirc_adv ....
            dcirc_stretch =  -1 * etabar_C * div.sel(longitude=slice(Cx_min,Cx_max),latitude=slice(Cy_min,Cy_max)).mean(dim=["longitude","latitude"]).values * area
            dcirc_adv =  -1 * contour_integral("normal", etap_C * u_C , etap_C * v_C).values
            dcirc_tilt = contour_integral("normal", -1 * omega_dv_dp , omega_du_dp, slice(Cx_min,Cx_max), slice(Cy_min,Cy_max) ).values

            # setup or update dictionary entry (np arrays) for each variable, for each vortex
            if i==0:
                prof_dict["area"]=area
                prof_dict["circulation"]=circ
                prof_dict["mass_flux"]=M
                prof_dict["dcirc_accum"]=dcirc_accum
                prof_dict["dcirc_stretch"]=dcirc_stretch
                prof_dict["dcirc_adv"]=dcirc_adv
                prof_dict["dcirc_tilt"]=dcirc_tilt
                prof_dict["dcirc_dt"]=dcirc_dt
            else:
                prof_dict["area"]=np.vstack([prof_dict["area"],area])
                prof_dict["circulation"]=np.vstack([prof_dict["circulation"],circ])
                prof_dict["mass_flux"]=np.vstack([prof_dict["mass_flux"],M])
                prof_dict["dcirc_accum"]=np.vstack([prof_dict["dcirc_accum"],dcirc_accum])
                prof_dict["dcirc_stretch"]=np.vstack([prof_dict["dcirc_stretch"],dcirc_stretch])
                prof_dict["dcirc_adv"]=np.vstack([prof_dict["dcirc_adv"],dcirc_adv])
                prof_dict["dcirc_tilt"]=np.vstack([prof_dict["dcirc_tilt"],dcirc_tilt])
                prof_dict["dcirc_dt"]=np.vstack([prof_dict["dcirc_dt"],dcirc_dt])

        # Each timestep gets an xr dataset built from the dictionaries we looped through (much quicker looping without xr)
        try:
            out_ds.append(xr.Dataset({var:(["track_id","pressure"],prof_dict[var]) for var in list(prof_dict.keys())},
                          coords={"track_id": (["track_id"], vortices.track_id),
                                  "pressure": (["pressure"], u.pressure.values),
                                  "time": tstamp}))
        except:
            # Just in case something goes wrong; rare, but there are many ways.
            print(tstamp,prof_dict["dcirc_adv"].shape,prof_dict["mass_flux"].shape, len(vortices))
            continue

    # Join up the list of xarray objects as final output. Just for parallelisation segment idx
    return xr.concat(out_ds,dim="time")


def get_thermodynamics(idx):
    out_ds=[]
    # NEED MEAN STATE FILES BEFORE CAN RUN THIS (for anomalies)

    period_seg=period[idx*fact:(idx+1)*fact]
    if len(period_seg)==0:
        print(idx,"Length 0")
    #print(period_seg)
    tstamp=pd.Timestamp(period_seg[0])
    month=calendar.month_abbr[tstamp.month]
    # lots of climatologies to load....
    u_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_x_wind_plevs_0p5deg.nc").x_wind
    v_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_y_wind_plevs_0p5deg.nc").y_wind
    T_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_air_temperature_plevs_0p5deg.nc").air_temperature
    q_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_specific_humidity_plevs_0p5deg.nc").specific_humidity
    rh_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_relative_humidity_plevs_0p5deg.nc").relative_humidity
    pv_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_potential_vorticity_plevs_0p5deg.nc").potential_vorticity
    te_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_equivalent_potential_temperature_plevs_0p5deg.nc").equivalent_potential_temperature

    u=load_file(tstamp-pd.Timedelta(3,"h"),"x_wind",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
    # interpolate from 0p5deg mean states to native grid. Okay since doing this in the background long-term means
    u_clim=u_clim.interp(longitude=u.longitude,latitude=u.latitude)
    v_clim=v_clim.interp(longitude=u.longitude,latitude=u.latitude)
    T_clim=T_clim.interp(longitude=u.longitude,latitude=u.latitude)
    q_clim=q_clim.interp(longitude=u.longitude,latitude=u.latitude)
    rh_clim=rh_clim.interp(longitude=u.longitude,latitude=u.latitude)
    pv_clim=pv_clim.interp(longitude=u.longitude,latitude=u.latitude)
    te_clim=te_clim.interp(longitude=u.longitude,latitude=u.latitude)
    
    for k, tstamp in enumerate(period_seg):
        tstamp=pd.Timestamp(tstamp)
        print(tstamp)
        if calendar.month_abbr[tstamp.month] != month:
            month=calendar.month_abbr[tstamp.month]
            u_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_x_wind_plevs_0p5deg.nc").x_wind
            v_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_y_wind_plevs_0p5deg.nc").y_wind
            T_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_air_temperature_plevs_0p5deg.nc").air_temperature
            q_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_specific_humidity_plevs_0p5deg.nc").specific_humidity
            rh_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_relative_humidity_plevs_0p5deg.nc").relative_humidity
            pv_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_potential_vorticity_plevs_0p5deg.nc").potential_vorticity
            te_clim=xr.open_dataset(f"/gws/nopw/j04/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_mean_{month}_equivalent_potential_temperature_plevs_0p5deg.nc").equivalent_potential_temperature
            u_clim=u_clim.interp(longitude=u.longitude,latitude=u.latitude)
            v_clim=v_clim.interp(longitude=u.longitude,latitude=u.latitude)
            T_clim=T_clim.interp(longitude=u.longitude,latitude=u.latitude)
            q_clim=q_clim.interp(longitude=u.longitude,latitude=u.latitude)
            rh_clim=rh_clim.interp(longitude=u.longitude,latitude=u.latitude)
            pv_clim=pv_clim.interp(longitude=u.longitude,latitude=u.latitude)
            te_clim=te_clim.interp(longitude=u.longitude,latitude=u.latitude)
        
        vortices=tab[tab.time==tstamp]
        if len(vortices)==0:
              continue
        else:
            data_dict={}
            data_dict["u"]=load_file(tstamp-pd.Timedelta(3,"h"),"x_wind",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
            data_dict["v"]=load_file(tstamp-pd.Timedelta(3,"h"),"y_wind",p=slice(100,None),sim=sim).sel(time=tstamp).compute()  
            w=load_file(tstamp-pd.Timedelta(3,"h"),"upward_air_velocity",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
            # different native UM grid
            w=w.interp(longitude=u.longitude,latitude=u.latitude)
            
            data_dict["q"]=load_file(tstamp-pd.Timedelta(3,"h"),"specific_humidity",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
            mr=mpcalc.mixing_ratio_from_specific_humidity(data_dict["q"])
            data_dict["rh"]=load_file(tstamp-pd.Timedelta(3,"h"),"relative_humidity",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
            T=load_file(tstamp-pd.Timedelta(3,"h"),"air_temperature",p=slice(100,None),sim=sim,stream="d").sel(time=tstamp).compute()
            # different native UM grid
            data_dict["T"]=T.interp(longitude=data_dict["q"].longitude,latitude=data_dict["q"].latitude)
    
            pvals=np.ones(w.shape)
            for i,p in enumerate(w.pressure.values):
                pvals[i,:,:]=p*pvals[i,:,:]
            
            theta=mpcalc.potential_temperature(pvals * units("hPa"), data_dict["T"]
                                              ).metpy.dequantify().rename("potential_temperature")
            Td=mpcalc.dewpoint_from_specific_humidity(pvals * units("hPa"), data_dict["T"], data_dict["q"])
            data_dict["theta_e"]=mpcalc.equivalent_potential_temperature(pvals * units("hPa"), data_dict["T"], Td
                                                           ).metpy.dequantify().rename("equivalent_potential_temperature")
            Td_sat=mpcalc.dewpoint_from_relative_humidity(data_dict["T"], 100*np.ones(data_dict["T"].shape) * units("percent"))
            data_dict["theta_e_sat"]=mpcalc.equivalent_potential_temperature(pvals * units("hPa"), data_dict["T"], Td_sat
                                                           ).metpy.dequantify().rename("saturated_equivalent_potential_temperature")
            sat_mr=mpcalc.saturation_mixing_ratio(T.pressure.values[:,None,None] * units("hPa"), T)
            data_dict["q_sat"] = mpcalc.specific_humidity_from_mixing_ratio(sat_mr).metpy.dequantify().rename("saturated_specific_humidity")
    
            omega=mpcalc.vertical_velocity_pressure(w, pvals * units("hPa") , data_dict["T"], mixing_ratio=mr).metpy.dequantify()
            pv = calculate_pv(data_dict["u"],data_dict["v"],omega,
                              theta,w.pressure.values,
                              u.longitude.values,u.latitude.values)
            data_dict["pv"]=xr.DataArray(pv,coords=u.coords,name="potential_vorticity")

            data_dict["u_anom"]=data_dict["u"].rename("x_wind_anomaly") - u_clim.sel(hour=tstamp.hour).values
            data_dict["v_anom"]=data_dict["v"].rename("y_wind_anomaly") - v_clim.sel(hour=tstamp.hour).values
            data_dict["T_anom"]=data_dict["T"].rename("air_temperature_anomaly") - T_clim.sel(hour=tstamp.hour).values
            data_dict["q_anom"]=data_dict["q"].rename("specific_humidity_anomaly") - q_clim.sel(hour=tstamp.hour).values
            data_dict["rh_anom"]=data_dict["q"].rename("relative_humidity_anomaly") - rh_clim.sel(hour=tstamp.hour).values
            data_dict["theta_e_anom"]=data_dict["theta_e"].rename("equivalent_potential_temperature_anomaly") - te_clim.sel(hour=tstamp.hour).values
            data_dict["pv_anom"]=data_dict["pv"].rename("potential_vorticity_anomaly") - pv_clim.sel(hour=tstamp.hour).values
            
            prof_dict={}
            for i in range(len(vortices)):
                vortex = vortices.iloc[i]
                C_width = min(vortex["vorticity_vertavg_lonwidth"],vortex["vorticity_vertavg_latwidth"])
                if C_width==0:
                    C_width=3.96 # 2 T63 grid cells
                vlat,vlon = vortex["lat"], vortex["lon"]
            
                Cx_min, Cx_max, Cy_min, Cy_max = vlon - C_width/2, vlon + C_width/2, vlat - C_width/2, vlat + C_width/2
                for var in list(data_dict.keys()):
                    # take averages over contour area:
                    C=data_dict[var].sel(latitude=slice(Cy_min,Cy_max),longitude=slice(Cx_min,Cx_max)).mean(dim=["latitude","longitude"])
                    if i == 0:
                        prof_dict[var]=C
                    else:
                        prof_dict[var]=xr.concat([prof_dict[var],C],dim="track_id")
                
            try:
                prof_dict=[prof_dict[var].assign_coords(track_id=vortices.track_id.values) for var in list(prof_dict.keys())]
                mergs=xr.merge(prof_dict,compat="override")
                out_ds.append(mergs)
            except:
                print("Problem at,",tstamp,prof_dict["pv"],vortices.track_id.values)
                continue

    return xr.concat(out_ds,dim="time")

# Not used in paper. Calculates apparent atmospheric heating diagnostic Q_1 (Luo and Yanai, MWR, 1984)
def get_heating(idx):
    out_ds=[]
    period_seg=period[idx*fact:(idx+1)*fact]
    if len(period_seg)==0:
        print("problem")
        sys.exit()
        
    for k, tstamp in enumerate(period_seg):
        tstamp=pd.Timestamp(tstamp)
        vortices=tab[tab.time==tstamp]
        print(tstamp)

        # files for time derivatives as with Circulation in get_circulations
        if k==0:
            T_m1=load_file(tstamp-pd.Timedelta(9,"h"),"air_temperature",p=slice(100,None),sim=sim,stream="d").sel(time=tstamp-pd.Timedelta(6,"h")).compute()
            T=load_file(tstamp-pd.Timedelta(3,"h"),"air_temperature",p=slice(100,None),sim=sim,stream="d").sel(time=tstamp).compute()
            T_p1=load_file(tstamp+pd.Timedelta(3,"h"),"air_temperature",p=slice(100,None),sim=sim,stream="d").sel(time=tstamp+pd.Timedelta(6,"h")).compute()
        else:
            T_m1=T
            T=T_p1
            T_p1=load_file(tstamp+pd.Timedelta(3,"h"),"air_temperature",p=slice(100,None),sim=sim,stream="d").sel(time=tstamp+pd.Timedelta(6,"h")).compute()

        if len(vortices)==0:
          continue
        
        w=load_file(tstamp-pd.Timedelta(3,"h"),"upward_air_velocity",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
        u=load_file(tstamp-pd.Timedelta(3,"h"),"x_wind",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
        v=load_file(tstamp-pd.Timedelta(3,"h"),"y_wind",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
        u=u.interp(longitude=T.longitude,latitude=T.latitude)
        v=v.interp(longitude=T.longitude,latitude=T.latitude)
        
        q=load_file(tstamp-pd.Timedelta(3,"h"),"specific_humidity",p=slice(100,None),sim=sim).sel(time=tstamp).compute()
        q=q.interp(longitude=T.longitude,latitude=T.latitude)
        mr=mpcalc.mixing_ratio_from_specific_humidity(q)

        psfc=load_file(tstamp-pd.Timedelta(3,"h"),"surface_air_pressure",sim=sim,stream="a").sel(time=tstamp).compute()
        # units conversion
        psfc=1/100*psfc.interp(longitude=T.longitude,latitude=T.latitude).values
        pvals=np.ones(w.shape)
        for i,p in enumerate(w.pressure.values):
            pvals[i,:,:]=p*pvals[i,:,:]

        theta=mpcalc.potential_temperature(pvals * units("hPa"), T).metpy.dequantify()
        omega=mpcalc.vertical_velocity_pressure(w, pvals * units("hPa"), T, mixing_ratio=mr).metpy.dequantify()

        cp = 1003.5 # J/kg/K
        Q1 = cp * xr.concat([T_m1,T,T_p1],dim="time").differentiate("time",datetime_unit="s").isel(time=1).rename("Q1")
        Q2 = cp * mpcalc.advection(T,u=u,v=v,crs=ccrs.PlateCarree()).metpy.dequantify().rename("Q2")
        # 100 factor for pressure units conversion
        Q3 = cp * ((pvals/np.broadcast_to(psfc,pvals.shape))**(8.314/cp) * omega * 1/100 * theta.differentiate("pressure")).rename("Q3")
        Q = (Q1 + Q2 + Q3).rename("Q")
        
        mydict={}
        for i in range(len(vortices)):
            vortex = vortices.iloc[i]
            C_width = min(vortex["vorticity_vertavg_lonwidth"],vortex["vorticity_vertavg_latwidth"])
            if C_width==0:
                C_width=3.96 # 2 T63 grid cells
            vlat,vlon = vortex["lat"], vortex["lon"]

            # take averages over contour areas:
            Cx_min, Cx_max, Cy_min, Cy_max = vlon - C_width/2, vlon + C_width/2, vlat - C_width/2, vlat + C_width/2
            C_Q1=Q1.sel(latitude=slice(Cy_min,Cy_max),longitude=slice(Cx_min,Cx_max)).mean(dim=["latitude","longitude"])
            C_Q2=Q2.sel(latitude=slice(Cy_min,Cy_max),longitude=slice(Cx_min,Cx_max)).mean(dim=["latitude","longitude"])
            C_Q3=Q3.sel(latitude=slice(Cy_min,Cy_max),longitude=slice(Cx_min,Cx_max)).mean(dim=["latitude","longitude"])
            C_Q=Q.sel(latitude=slice(Cy_min,Cy_max),longitude=slice(Cx_min,Cx_max)).mean(dim=["latitude","longitude"])

            if i==0:
                mydict["Q1"]=C_Q1
                mydict["Q2"]=C_Q2
                mydict["Q3"]=C_Q3
                mydict["Q"]=C_Q
            else:
                mydict["Q1"]=xr.concat([mydict["Q1"],C_Q1],dim="track_id")
                mydict["Q2"]=xr.concat([mydict["Q2"],C_Q2],dim="track_id")
                mydict["Q3"]=xr.concat([mydict["Q3"],C_Q3],dim="track_id")
                mydict["Q"]=xr.concat([mydict["Q"],C_Q],dim="track_id")

        try:
            mydict=[mydict[var].assign_coords(track_id=vortices.track_id.values) for var in list(mydict.keys())]
            mergs=xr.merge(mydict)
            out_ds.append(mergs)
        except:
            print("Problem at,",tstamp,mydict["Q"],vortices.track_id.values)
            continue

    print(idx,out_ds)
    return xr.concat(out_ds,dim="time")


parser=argparse.ArgumentParser()
parser.add_argument("-s", "--sim", required=False, default='n2560_RAL3p3_tuned')
parser.add_argument("-u", "--update", required=False)
args = parser.parse_args()
sim=args.sim
if "n2560" in sim:
    grid_area=5*7
    fpath="dyamond3"
elif "km4p4" in sim:
    grid_area=4.4**2
    fpath=sim
elif "n1280" in sim:
    grid_area=11*13
    fpath="dyamond3"

#### Load JJAS TRACK vortices in relevant domain #### 
file = f"/gws/ssde/j25b/cmip6_track/DYAMOND3/TC/DYAMOND3_{sim}_vor_vertavg_T63/tr_trs_pos.2day_addvor_addmslp_add10mw.new"
variable_names = [
    *[f"vorticity_{n}hPa" for n in [850, 700, 600, 500, 400, 300, 200]],
    "mslp",
    "vmax_10m",
]
vortices = huracanpy.load(file, source="TRACK", variable_names=variable_names)
vortices = vortices.hrcn.add_is_land()

vortices["lon"] = ((vortices.lon + 180) % 360) - 180
vortices = vortices.where((vortices.lon>-45) & (vortices.lon<15) & (vortices.lat>5) & (vortices.lat<25), drop=True) # East Atlantic domain crop
vortices = vortices.where(vortices.time.dt.month.isin([6,7,8,9,10]),drop=True) # JJASO crop
period = pd.unique(vortices.time.values)

if args.update is None:
    p=Pool(10)
    out = p.map(get_table,np.arange(10))
    #out = get_table(0) # use to test
    out = pd.concat(out)
    out = out.sort_values(by="time")
    out.to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)

# all following updates use the csv files rather than native TRACK files as we need the contour areas.

elif args.update=="tilt":
    tab = pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
    tab["time"] = pd.to_datetime(tab.time)

    psize=40
    p=Pool(psize)
    fact=int(len(period)/(psize-1))
    out = p.map(tilt_update,np.arange(psize))
    out = pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)


elif args.update=="phase_space":
    tab = pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
    tab["time"] = pd.to_datetime(tab.time)
    period = pd.unique(tab.time.values)

    psize=16
    p=Pool(psize)
    fact=int(len(period)/(psize-1))
    out = p.map(phase_space_params,np.arange(psize))
    out = pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)


elif args.update=="circulation":
    tab = pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
    tab["time"] = pd.to_datetime(tab.time)
    period = pd.unique(tab.time.values)

    psize=15
    fact=int(len(period)/(psize-1))
    p=Pool(psize)
    out = p.map(get_circulations,np.arange(psize))
    out = xr.concat(out,dim="time")
    out = out.sortby("time")
    out.to_netcdf(f"Huracan/Seed_vortices/Vertical_profiles/DY3_{sim}_TRACK_ATWA_vortex_circulation.nc")


elif args.update=="thermodynamics":
    tab = pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
    tab["time"] = pd.to_datetime(tab.time)
    period = pd.unique(tab.time.values)

    psize=15
    fact=int(len(period)/psize-1)
    p=Pool(psize)
    out = p.map(get_thermodynamics,np.arange(psize))
    out = xr.concat(out,dim="time")
    out = out.sortby("time")
    out.to_netcdf(f"Huracan/Seed_vortices/Vertical_profiles/DY3_{sim}_TRACK_ATWA_vortex_thermodynamics.nc")

    
elif args.update=="heating":
    tab = pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
    tab["time"] = pd.to_datetime(tab.time)
    period = pd.unique(tab.time.values)

    psize=15
    fact=int(len(period)/psize-1)
    p=Pool(psize)
    out = p.map(get_heating,np.arange(psize))
    out = xr.concat(out,dim="time")
    out = out.sortby("time")
    out.to_netcdf(f"Huracan/Seed_vortices/Vertical_profiles/DY3_{sim}_TRACK_ATWA_vortex_heating.nc")