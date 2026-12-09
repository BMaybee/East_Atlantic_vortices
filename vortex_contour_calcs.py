# IMPORTANT NOTE: all functions here have been designed for serial parallel computing.
# In all cases, idx is the index in an equal-sized split of a timeseries. The index is fed into a multiprocessing Pool.
# The multiprocessing is handled in TRACK_vortex_tables.py. The contents of the functions stand independent, hence own script.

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
    # NEED MEAN STATE MONTHLY CLIMATOLOGIES COMPUTED BEFORE CAN RUN THIS (for anomalies)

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
