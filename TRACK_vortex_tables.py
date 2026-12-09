from utils import *
from vortex_contours_calcs import *
import cartopy.geodesic as cgeo

# NOTE: most aspects script designed for use in serial parallel processing via multiprocessing Pool


# TRACK data reduced to 6 hourly and time coord often integer count since first timestep; function translates from real time
def get_tidx(tstamp):
    tstamp = pd.Timestamp(tstamp)
    return 1 + (tstamp - pd.Timestamp('20200120 00:00')).days * 4 + int(tstamp.hour/6)

def get_distmat(a, index):
    i,j = np.indices(a.shape, sparse=True)
    return np.sqrt((i-index[0])**2 + (j-index[1])**2)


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
        natvor_path="/gws/ssde/j25b/kscale/USERS/kihodges/glm.n1280_GAL9_v2/dyamond3_glm.n1280_GAL9_v2_vor850.nc"
        t63vor_path="/gws/ssde/j25b/kscale/USERS/kihodges/glm.n1280_GAL9_v2/dyamond3_glm.n1280_GAL9_v2_vor_vertavg_T63filt.nc"
    elif sim=="n1280_10km-CoMA9":
        natvor_path="/gws/ssde/j25b/kscale/USERS/kihodges/glm.10km-CoMA9/TEMP/dyamond3_n1280_10km-CoMA9_vor850.nc"
        t63vor_path="/gws/ssde/j25b/kscale/USERS/kihodges/glm.10km-CoMA9/TEMP/dyamond3_n1280_10km-CoMA9_vor_vertavg_T63filt.nc"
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

    
    
# Get Hart phase space thermal wind parameters (but not asymmetry B)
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

        
################################################################################
parser=argparse.ArgumentParser()
parser.add_argument("-s", "--sim", required=False, default='n2560_RAL3p3_tuned')
parser.add_argument("-u", "--update", required=False)
################################################################################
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