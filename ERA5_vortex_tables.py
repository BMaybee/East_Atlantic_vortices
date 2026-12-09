from utils import *


def load_era5_vortices(year,tc=False):
    if not tc:
        file = "/gws/ssde/j25b/huracan/data/tracks/tropical_cyclones/TRACK/ERA5/NH/ERA5_%04d_VOR_VERTAVG_T63/tr_trs_pos.2day_addT63vor_addmslp_add925wind_add10mwind.new"%year
    else:
        file = "/gws/ssde/j25b/huracan/data/tracks/tropical_cyclones/TRACK/ERA5/NH/ERA5_%04d_VOR_VERTAVG_T63/tr_trs_pos.2day_addT63vor_addmslp_add925wind_add10mwind.tcident.new"%year
        
    variable_names = [
        *[f"vorticity_{n}hPa" for n in [850, 700, 600, 500, 400, 300, 200]],
        "mslp",
        "vmax_925hPa",
        "vmax_10m",
    ]
    vortices = huracanpy.load(file, source="TRACK", variable_names=variable_names)
    vortices = vortices.drop([var for var in list(vortices.data_vars) if "vorticity_" in var]) # NOTE REMOVING ALL PLEV VORTICITY INFO - THIS MAY BE TOO FAR! Reduces data volume significantly.
    vortices = vortices.hrcn.add_is_land()
    
    vortices["lon"] = ((vortices.lon + 180) % 360) - 180
    vortices = vortices.where((vortices.lon>-45) & (vortices.lon<15) & (vortices.lat>0) & (vortices.lat<25), drop=True)
    vortices = vortices.where(vortices.time.dt.month.isin([6,7,8,9,10]),drop=True)
    return vortices
    

   
def get_table(year):
    era5_2020=load_era5_vortices(year)
    out=[]
    for t in np.unique(era5_2020.time):
        tab=era5_2020.where(era5_2020.time==t,drop=True).to_dataframe()
        tab.insert(0,"tstamp",tab.time)
        tab.insert(1,"id",tab.track_id)
        tab=tab.drop(["time","track_id"],axis=1)
        out.append(tab.rename(columns={"tstamp":"time","id":"track_id"}))

    pd.concat(out).to_csv(f"~/Huracan/Seed_vortices/ERA5_{year}_TRACK_ATWA_vortices.csv",index=False)



# Vortex environmental sampling; compute mean conditions over 200-600km annulus centred on track vortex centroid
def environmental_field_sampling(idx):
    
    def get_env_means(row,tcw,rh,shear,satdef):
        clon,clat=row.lon,row.lat
        # first do crop to relevant domain via lazy loading - reduce time on where statements. 10deg bounding box encompasses 800km outer annulus radius
        tcw=tcw.sel(time=tstamp,latitude=slice(clat+10,clat-10),longitude=slice(clon-10,clon+10))
        rh=rh.sel(time=tstamp,latitude=slice(clat+10,clat-10),longitude=slice(clon-10,clon+10))
        shear=shear.sel(time=tstamp,latitude=slice(clat+10,clat-10),longitude=slice(clon-10,clon+10))
        satdef=satdef.sel(time=tstamp,latitude=slice(clat+10,clat-10),longitude=slice(clon-10,clon+10))
        
        # Get annulus mask
        dists=xr.apply_ufunc(haversine,tcw.longitude,tcw.latitude,clon,clat)
        annulus=dists.where((dists>args.in_rad) & (dists<args.out_rad)).fillna(0)
        # Apply and take mean
        row["tcw_env"]=np.nanmean(tcw.where(annulus!=0))
        row["rh600_env"]=np.nanmean(rh.sel(pressure_level=600).where(annulus!=0))
        row["rh850_env"]=np.nanmean(rh.sel(pressure_level=850).where(annulus!=0))
        row["shear_env"]=np.nanmean(shear.where(annulus!=0))
        row["satdef600_env"]=np.nanmean(satdef.where(annulus!=0))
        """
        samp_rad=5
        row["tcw_env"]=float(tcw.sel(latitude=slice(clat+samp_rad,clat-samp_rad),longitude=slice(clon-samp_rad,clon+samp_rad)).mean())
        row["r600_env"]=float(rh.sel(pressure_level=600,latitude=slice(clat+samp_rad,clat-samp_rad),longitude=slice(clon-samp_rad,clon+samp_rad)).mean())
        row["r850_env"]=float(rh.sel(pressure_level=850,latitude=slice(clat+samp_rad,clat-samp_rad),longitude=slice(clon-samp_rad,clon+samp_rad)).mean())
        row["shear_env"]=float(shear.sel(latitude=slice(clat+samp_rad,clat-samp_rad),longitude=slice(clon-samp_rad,clon+samp_rad)).mean())
        row["satdef600_env"]=float(satdef.sel(latitude=slice(clat+samp_rad,clat-samp_rad),longitude=slice(clon-samp_rad,clon+samp_rad)).mean())
        """
        return row

    period_seg=period[idx*fact:(idx+1)*fact]

    tab=[]
    j=0
    for tstamp in period_seg:
        print(tstamp)
        tstamp=pd.Timestamp(tstamp)
        df=vortices[vortices.time==tstamp]
        #tstamp=tstamp-pd.Timedelta(6,"h") # time lag used on original 10deg sampling, but not standard in TC literature
        
        if tstamp.dayofyear>j:
            j=tstamp.dayofyear
            tcw=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/DYAMOND3/ERA5/tcwv_2020{tstamp.month:02d}{tstamp.day:02d}.nc"
                               ).rename({"valid_time":"time"}).tcwv.isel(time=[0,6,12,18])
            q=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/DYAMOND3/ERA5/q_2020{tstamp.month:02d}{tstamp.day:02d}.nc"
                             ).sel(pressure_level=[850,600]).rename({"valid_time":"time"}).q.isel(time=[0,6,12,18])
            T=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/DYAMOND3/ERA5/t_2020{tstamp.month:02d}{tstamp.day:02d}.nc"
                             ).sel(pressure_level=[850,600]).rename({"valid_time":"time"}).t.isel(time=[0,6,12,18])
            rh=mpcalc.relative_humidity_from_specific_humidity(q.pressure_level.values[None,:,None,None] * units("hPa"), 
                                                                   T, q).metpy.dequantify()
            sat_mr=mpcalc.saturation_mixing_ratio(600*np.ones(T[:,0,:,:].shape) * units("hPa"),
                                                 T.sel(pressure_level=600))
            satdef = q.sel(pressure_level=600) - mpcalc.specific_humidity_from_mixing_ratio(sat_mr).metpy.dequantify()

            u=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/DYAMOND3/ERA5/u_2020{tstamp.month:02d}{tstamp.day:02d}.nc"
                             ).sel(pressure_level=[850,200]).rename({"valid_time":"time"}).u.isel(time=[0,6,12,18])
            v=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/DYAMOND3/ERA5/v_2020{tstamp.month:02d}{tstamp.day:02d}.nc"
                             ).sel(pressure_level=[850,200]).rename({"valid_time":"time"}).v.isel(time=[0,6,12,18])
            shear=np.sqrt((u.sel(pressure_level=200)-u.sel(pressure_level=850))**2 
                              + (v.sel(pressure_level=200)-v.sel(pressure_level=850))**2)
            del(u,v)
            
        df=df.apply(get_env_means,args=(tcw,rh,shear,satdef,),axis=1)
        tab.append(df)

    return pd.concat(tab)


    
# Vortex MCS sampling, i.e. mean fields under MCS binary mask within 300km radius of track centroid
def mcs_sampling(idx):

    def get_mcs_vars(row,tb,precip,slice_rad=5):
        clon,clat=row.lon,row.lat
        # first do crop to relevant domain via lazy loading - reduce time on where statements. 5deg bounding box encompasses 300km inner annulus radius
        mcs=mcs_mask.sel(time=tstamp,latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        tb=tb.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        precip=precip.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))

        # Get annulus mask
        dists=xr.apply_ufunc(haversine,mcs.longitude,mcs.latitude,clon,clat)
        annulus=dists.where(dists<args.mcs_rad).fillna(0)
        # Apply and take mean
        mcs=mcs.where(annulus!=0).fillna(0)
        precip=precip.where(mcs.values>0)
        tb=tb.where(mcs.values>0)
    
        if mcs.size==0 :
            print(row.track_id,row.lon,row.time)
            for var in ["mcs_cover","mcs_tmean","mcs_tmin","mcs_rain_mean","mcs_rain_vol","mcs_rain_max"]: 
                row[var]=np.nan
        elif np.nanmean(np.sign(mcs)) == 0:
            for var in ["mcs_tmean","mcs_tmin","mcs_rain_mean","mcs_rain_vol","mcs_rain_max"]: 
                row[var]=np.nan
            row["mcs_cover"]=0
        else:
            row["mcs_cover"] = np.nanmean(np.sign(mcs))
            row["mcs_tmean"] = np.nanmean(tb)
            row["mcs_tmin"] = np.nanmin(tb)
            row["mcs_rain_mean"] = np.nanmean(precip)
            row["mcs_rain_vol"] = np.nansum(precip)
            row["mcs_rain_max"] = np.nanmax(precip)
        return row.filter(regex="mcs")
        
    period_seg=period[idx*fact:(idx+1)*fact]
    mcs_mask=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/VORTEX_PAPER/obs_ea-waf_MCS_outputs_{year}/lam_MCS_track_masks.nc").mcs_mask
    
    tab=[]
    j=0
    for tstamp in period_seg:
        print(tstamp)
        tstamp=pd.Timestamp(tstamp)
        df=vortices[vortices.time==tstamp]
        tb=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/VORTEX_PAPER/Tb_files/Tb_{year}{tstamp.month:02d}{tstamp.day:02d}{tstamp.hour:02d}.nc").Tb.rename(
                                {"lat":"latitude","lon":"longitude"}).sel(longitude=slice(-40,30),latitude=slice(0,25))
        rain=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/aaaslam/DYAMOND3/IMERG/IMERG_{year}{tstamp.month:02d}{tstamp.day:02d}{tstamp.hour:02d}_0p1deg_CTC.nc").sel(
                                longitude=slice(-40,30),latitude=slice(0,25)).precipitation

        mcs=df.apply(get_mcs_vars,args=(tb.sel(time=tstamp),rain),axis=1)
        tab.append(pd.concat([df,mcs],axis=1))
        
    return pd.concat(tab)
    
    


parser=argparse.ArgumentParser()
parser.add_argument("-y", "--year", required=False, default=2020, type=int)
parser.add_argument("-u", "--update", required=True)
parser.add_argument("-r1", "--in_rad", required=False, default=200, type=int)
parser.add_argument("-r2", "--out_rad", required=False, default=600, type=int)
parser.add_argument("-rmcs", "--mcs_rad", required=False, default=300, type=int)
args = parser.parse_args()
year=args.year

if args.update=="table":
    get_table(year)

else:
    vortices=pd.read_csv(f"~/Huracan/Seed_vortices/ERA5_{year}_TRACK_ATWA_vortices_ENVannulus.csv")
    vortices["time"]=pd.to_datetime(vortices.time)
    period=pd.unique(vortices.time)
    
    if args.update=="env":
        psize=20
        fact=int(len(period)/psize)
        p=Pool(psize)
        out=p.map(environmental_field_sampling,np.arange(psize))
        out=pd.concat(out)
        out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/Tables/ERA5_{year}_TRACK_ATWA_vortices_ENVannulus{args.in_rad}-{args.out_rad}km.csv",index=False)

    elif args.update=="mcs":
        #vortices_noMCS=vortices[vortices.time<"2020-07-01 06:00:00"]
        vortices=vortices[vortices.time>="2020-07-01 06:00:00"]
        period=pd.unique(vortices.time)
        psize=20
        fact=int(len(period)/psize)
        p=Pool(psize)
        out=p.map(mcs_sampling,np.arange(psize))
        out=pd.concat(out).sort_values(by="time").to_csv(f"Huracan/Seed_vortices/ERA5_{year}_TRACK_ATWA_vortices_ENVannulus{args.mcs_rad}mcs.csv")#,index=False)
