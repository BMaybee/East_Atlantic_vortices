from utils import *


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


# Vortex MCS sampling, i.e. mean fields under MCS binary mask within 300km radius of track centroid
def mcs_sampling(idx):

    def get_mcs_vars(row,tb,precip,mass_flux,olr_crf,sw_crf,slice_rad=5):
        clon,clat=row.lon,row.lat
        # first do crop to relevant domain via lazy loading - reduce time on where statements. Default 5deg bounding box encompasses 300km inner annulus radius
        mcs=mcs_mask.sel(time=tstamp,method="nearest").sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        tb=tb.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        precip=precip.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        mass_flux=mass_flux.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        olr_crf=olr_crf.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        sw_crf=sw_crf.sel(latitude=slice(clat-slice_rad,clat+slice_rad),longitude=slice(clon-slice_rad,clon+slice_rad))
        
        # Get annulus mask. USING 300KM RADIUS
        dists=xr.apply_ufunc(haversine,mcs.longitude,mcs.latitude,clon,clat)
        annulus=dists.where(dists<300).fillna(0)
        # Apply and take mean
        mcs=mcs.where(annulus!=0).fillna(0)
        precip=precip.where(mcs.values>0)
        tb=tb.where(mcs.values>0)
        mass_flux=mass_flux.where(mcs.values>0)
        olr_crf=olr_crf.where(mcs.values>0)
        sw_crf=sw_crf.where(mcs.values>0)
    
        if mcs.size==0 :
            print(row.track_id,row.lon,row.time)
            for var in ["mcs_cover","mcs_tmean","mcs_tmin","mcs_rain_mean","mcs_rain_vol","mcs_rain_max",
                        "mcs_mass_flux800","mcs_mass_flux300","mcs_toa_lw_crf","mcs_toa_sw_crf"]:
                row[var]=np.nan
        elif np.nanmean(np.sign(mcs)) == 0:
            for var in ["mcs_tmean","mcs_tmin","mcs_rain_mean","mcs_rain_vol","mcs_rain_max", 
                        "mcs_mass_flux800","mcs_mass_flux300","mcs_toa_lw_crf","mcs_toa_sw_crf"]:
                row[var]=np.nan
        else:
            row["mcs_cover"] = np.nanmean(np.sign(mcs))
            row["mcs_tmean"] = np.nanmean(tb)
            row["mcs_tmin"] = np.nanmin(tb)
            row["mcs_rain_mean"] = np.nanmean(precip)
            row["mcs_rain_vol"] = np.nansum(precip)
            row["mcs_rain_max"] = np.nanmax(precip)
            row["mcs_mass_flux800"] = np.nanmean(mass_flux.sel(pressure=800))
            row["mcs_mass_flux300"] = np.nanmean(mass_flux.sel(pressure=300))
            row["mcs_toa_lw_crf"] = np.nanmean(olr_crf)
            row["mcs_toa_sw_crf"] = np.nanmean(sw_crf)
        return row.filter(regex="mcs")       
    
    period_seg=period[idx*fact:(idx+1)*fact]
    mcs_mask=xr.open_dataset(f"/gws/ssde/j25b/kscale/USERS/bmaybee/simpleTrack_MCS_outputs/dyamond3_{sim}_ea-waf_MCS_track_masks.nc").mcs_mask
    
    tab=[]
    j=0
    for tstamp in period_seg:
        print(tstamp)
        tstamp=pd.Timestamp(tstamp)
        df=vortices[vortices.time==tstamp]
        if tstamp.hour==0 or tstamp.hour==12 or j==0:
            if "RAL" in sim:
                precip=3600*load_file(tstamp,"stratiform_rainfall_flux",sim=sim,stream="b").compute()
            else:
                precip=3600*load_file(tstamp,"precipitation_flux",sim=sim,stream="b").compute()
            # interpolate to 1deg so can mask by tracked MCS footprints
            precip=precip.interp(longitude=np.arange(-45,25,0.1),latitude=np.arange(0,25,0.1))
            olr=load_file(tstamp,"toa_outgoing_longwave_flux",sim=sim,stream="a").compute()
            olr_clear=load_file(tstamp,"toa_outgoing_longwave_flux_assuming_clear_sky",sim=sim,stream="a").compute()
            olr_crf=(olr-olr_clear).interp(longitude=np.arange(-45,25,0.1),latitude=np.arange(0,25,0.1))
            sw=load_file(tstamp,"toa_outgoing_shortwave_flux",sim=sim,stream="a").compute()
            sw_clear=load_file(tstamp,"toa_outgoing_shortwave_flux_assuming_clear_sky",sim=sim,stream="a").compute()
            sw_crf=(sw-sw_clear).interp(longitude=np.arange(-45,25,0.1),latitude=np.arange(0,25,0.1))
            tb=tb_from_olr(olr)
            tb=tb.interp(longitude=np.arange(-45,25,0.1),latitude=np.arange(0,25,0.1))
            
            T=load_file(tstamp-pd.Timedelta(3,"h"),"air_temperature",sim=sim,stream="d",p=[300,800])
            q=load_file(tstamp-pd.Timedelta(3,"h"),"specific_humidity",sim=sim,p=[300,800])
            q=q.interp(longitude=T.longitude,latitude=T.latitude)
            mr=mpcalc.mixing_ratio_from_specific_humidity(q)
            w=load_file(tstamp-pd.Timedelta(3,"h"),"upward_air_velocity",sim=sim,p=[300,800])
            mass_flux=w*mpcalc.density(w.pressure.values[:,None,None] * units("hPa"), T, mr).metpy.dequantify()
            mass_flux=mass_flux.interp(longitude=np.arange(-45,25,0.1),latitude=np.arange(0,25,0.1))
            j+=1

        mcs=df.apply(get_mcs_vars,args=(tb.sel(time=tstamp,method="nearest"),
                                        precip.sel(time=tstamp,method="nearest"),
                                        mass_flux.sel(time=tstamp,method="nearest"),
                                        olr_crf.sel(time=tstamp,method="nearest"),
                                        sw_crf.sel(time=tstamp,method="nearest")),axis=1)
        tab.append(pd.concat([df,mcs],axis=1))
        
    return pd.concat(tab)


# Vortex environmental sampling; compute mean conditions over 200-600km annulus centred on track vortex centroid
def environmental_field_sampling(idx):

    def get_env_means_annulus (row,tcw,lhfx,rh,shear,satdef):
        clon,clat=row.lon,row.lat
        # first do crop to relevant domain via lazy loading - reduce time on where statements. 10deg bounding box encompasses literature 800km outer annulus radius
        tcw=tcw.sel(time=tstamp,latitude=slice(clat-10,clat+10),longitude=slice(clon-10,clon+10))
        lhfx=lhfx.sel(time=tstamp,latitude=slice(clat-10,clat+10),longitude=slice(clon-10,clon+10))
        rh=rh.sel(time=tstamp,latitude=slice(clat-10,clat+10),longitude=slice(clon-10,clon+10))
        shear=shear.sel(time=tstamp,latitude=slice(clat-10,clat+10),longitude=slice(clon-10,clon+10))
        satdef=satdef.sel(time=tstamp,latitude=slice(clat-10,clat+10),longitude=slice(clon-10,clon+10))

        # Get annulus mask. Using 200-600km radii post ERA5 checks
        dists=xr.apply_ufunc(haversine,tcw.longitude,tcw.latitude,clon,clat)
        annulus=dists.where((dists>200) & (dists<600)).fillna(0)
        # Apply and take mean
        row["tcw_env"]=np.nanmean(tcw.where(annulus!=0))
        row["lhfx_env"]=np.nanmean(lhfx.where(annulus!=0))
        # Vertical fields are on a different horizontal grid - common, at least
        dists=xr.apply_ufunc(haversine,rh.longitude,rh.latitude,clon,clat)
        # USING 200-600km ANNULUS POST ERA5 CHECKS
        annulus=dists.where((dists>200) & (dists<600)).fillna(0)
        row["rh600_env"]=np.nanmean(rh.sel(pressure=600).where(annulus!=0))
        row["rh850_env"]=np.nanmean(rh.sel(pressure=850).where(annulus!=0))
        row["shear_env"]=np.nanmean(shear.where(annulus!=0))
        row["satdef600_env"]=np.nanmean(satdef.where(annulus!=0))
        return row

    period_seg=period[idx*fact:(idx+1)*fact]

    tab=[]
    j=0
    for tstamp in period_seg:
        print(tstamp)
        df=vortices[vortices.time==tstamp]
        ### environmental sampling - shift the sample time to 6 hours BEFORE the vortex: - this is not standard in TC literature, not using in final version.
        #tstamp=tstamp - pd.Timedelta(6,"h")
        # further 6hr proxy shift to deal with the blumin offset in vertical fields. Also done in contemporaneous sampling (twoD_field)
        tstampProx=tstamp-pd.Timedelta(6,"h")
        tstampCloud=tstamp-pd.Timedelta(30,"m")
        
        if tstampProx.hour==0 or tstampProx.hour==12 or j==0:
            lhfx=load_file(tstampProx,"surface_upward_latent_heat_flux",sim=sim,stream="a").compute()
            tcw=load_file(tstampProx,"m01s30i461",sim=sim,stream="b").compute()
            rh=load_file(tstampProx,"relative_humidity",sim=sim,stream="c",p=[600,850]).compute()
            
            q=load_file(tstampProx,"specific_humidity",sim=sim,stream="c",p=600).compute()
            T=load_file(tstampProx,"air_temperature",sim=sim,stream="d",p=600).compute()
            T=T.interp(longitude=q.longitude,latitude=q.latitude)
            sat_mr=mpcalc.saturation_mixing_ratio(600*np.ones(T.shape) * units("hPa"), T)
            satdef = q - mpcalc.specific_humidity_from_mixing_ratio(sat_mr).metpy.dequantify()

            u=load_file(tstampProx,"x_wind",sim=sim,stream="c",p=[200,850]).compute()
            v=load_file(tstampProx,"y_wind",sim=sim,stream="c",p=[200,850]).compute()
            shear=np.sqrt((u.sel(pressure=200)-u.sel(pressure=850))**2 
                              + (v.sel(pressure=200)-v.sel(pressure=850))**2)
            del(u,v)
            j+=1
        df=df.apply(get_env_means_annulus,args=(tcw,lhfx,rh,shear,satdef,),axis=1)
        tab.append(df)

    return pd.concat(tab)


###########################################################################
parser=argparse.ArgumentParser()
parser.add_argument("-u", "--update")
parser.add_argument("-s", "--sim", required=False, default='n1280_GAL9')
args = parser.parse_args()
###########################################################################

update=args.update
sim=args.sim

# Must have used TRACK_vortex_tables.py first to get a csv file to work with
vortices=pd.read_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv")
vortices["time"]=pd.to_datetime(vortices.time)
vortices=vortices[vortices.time.dt.month<7]
period=pd.unique(vortices.time)


if update=="aews":
    aew600=load_track_aews(f"/gws/ssde/j25b/cmip6_track/DYAMOND3/EW/DYAMOND3_{sim}_vor600_T63/tr_trs_pos.gz")
    aew850=load_track_aews(f"/gws/ssde/j25b/cmip6_track/DYAMOND3/EW/DYAMOND3_{sim}_vor850_T63/tr_trs_pos.gz")

    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(identify_aew,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)


elif update=="fields2d":
    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(twoD_field_sampling,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)


elif update=="env":
    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(environmental_field_sampling,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices.csv",index=False)


elif update=="mcs":
    vortices=vortices[vortices.time.dt.month>6] # WARNING: GETS RID OF JUNE DATA - no MCS tracks. Hence save to different file name
    period=pd.unique(vortices.time)
    
    psize=20
    fact=int(len(period)/psize)
    p=Pool(psize)
    out=p.map(mcs_sampling,np.arange(psize))
    out=pd.concat(out)
    out.sort_values(by="time").to_csv(f"Huracan/Seed_vortices/DY3_{sim}_TRACK_ATWA_vortices_MCSradius.csv",index=False)
