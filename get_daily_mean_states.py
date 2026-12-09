from utils import import *
warnings.filterwarnings("ignore")

# NOTE - this file is designed to use multiprocessing and thus must be run on a server which supports parallel processing.
# Fundamental to efficient calculation of mean state.


# Ssplit threads over segments of full period
def parallelise(idx):
    fact=int(len(period)/psize)
    period_seg=period[idx*fact:(idx+1)*fact]

    j=0
    for date in period_seg:
        print(date)
        day_arrs=[]
        day_counts=[]

        if args.hour is None:
            hrs=[0,12]
        else:
            hrs=[12*int(args.hour/12)]
            
        for hr in hrs:
            # first go through all the options where we need to do some calculations from available diagnostics
            if var=="equivalent_potential_temperature":
                q=load_file(date+pd.Timedelta(hr,"h"),"specific_humidity",p=plev,sim=sim,stream="c").compute()
                mr=mpcalc.mixing_ratio_from_specific_humidity(q)
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",p=plev,sim=sim,stream="d").compute()
    
                pvals=np.ones(q.shape)
                for i,p in enumerate(q.pressure.values):
                    pvals[:,i,:,:]=p*pvals[:,i,:,:]
                Td=mpcalc.dewpoint_from_specific_humidity(pvals * units("hPa"), T, q)
                ffile=mpcalc.equivalent_potential_temperature(pvals * units("hPa"), T, Td).metpy.dequantify()

            elif var=="potential_temperature":
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",p=plev,sim=sim,stream="d").compute()
    
                pvals=np.ones(T.shape)
                for i,p in enumerate(T.pressure.values):
                    pvals[:,i,:,:]=p*pvals[:,i,:,:]
                ffile=mpcalc.potential_temperature(pvals * units("hPa"), T).metpy.dequantify()

            elif var=="potential_vorticity":
                u=load_file(date+pd.Timedelta(hr,"h"),"x_wind",p=plev,sim=sim,stream="c").compute()
                v=load_file(date+pd.Timedelta(hr,"h"),"y_wind",p=plev,sim=sim,stream="c").compute()  
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",p=plev,sim=sim,stream="d").compute() # don't need to regrid as using args.coarsen=True
    
                pvals=np.ones(u.shape)
                for i,p in enumerate(u.pressure.values):
                    pvals[:,i,:,:]=p*pvals[:,i,:,:]
                theta=mpcalc.potential_temperature(pvals * units("hPa"), T)
                ffile = mpcalc.potential_vorticity_baroclinic(theta, pvals * units("hPa"), u, v).metpy.dequantify() 
                
            elif var=="moist_static_energy":
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",p=plev,sim=sim,stream="d").compute()
                z=load_file(date+pd.Timedelta(hr,"h"),"geopotential_height",p=plev,sim=sim,stream="d").compute()
                q=load_file(date+pd.Timedelta(hr,"h"),"specific_humidity",p=plev,sim=sim,stream="c").compute()

                cp,g,Lc=1.005,9.81,2.26e6
                ffile=cp*T + g*z + Lc*q

            elif var=="mass_flux":
                w=load_file(date+pd.Timedelta(hr,"h"),"upward_air_velocity",sim=sim,p=plev,stream="c").compute()
                q=load_file(date+pd.Timedelta(hr,"h"),"specific_humidity",sim=sim,p=plev,stream="c").compute()
                mr=mpcalc.mixing_ratio_from_specific_humidity(q)
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",sim=sim,stream="d",p=plev).compute()
                ffile=w*mpcalc.density(w.pressure.values[:,None,None] * units("hPa"), T, mr).metpy.dequantify()

            elif var=="deep_layer_shear":
                u=load_file(date+pd.Timedelta(hr,"h"),"x_wind",sim=sim,p=[200,850],stream="c").compute()
                v=load_file(date+pd.Timedelta(hr,"h"),"y_wind",sim=sim,p=[200,850],stream="c").compute()
                ffile=np.sqrt((u.sel(pressure=200)-u.sel(pressure=850))**2 
                              + (v.sel(pressure=200)-v.sel(pressure=850))**2)

            elif var=="saturation_deficit":
                q=load_file(date+pd.Timedelta(hr,"h"),"specific_humidity",sim=sim,p=plev,stream="c").compute()
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",sim=sim,p=plev,stream="d").compute()
                #print(q,T)
                sat_mr=mpcalc.saturation_mixing_ratio(T.pressure.values[:,None,None] * units("hPa"), T)
                q_sat=mpcalc.specific_humidity_from_mixing_ratio(sat_mr).metpy.dequantify()

                ffile = q-q_sat

            elif var=="ltrh":
                q=load_file(date+pd.Timedelta(hr,"h"),"specific_humidity",sim=sim,p=slice(600,1000),stream="c").compute()
                T=load_file(date+pd.Timedelta(hr,"h"),"air_temperature",sim=sim,stream="d",p=slice(600,1000)).compute()
                sat_mr=mpcalc.saturation_mixing_ratio(T.pressure.values[None,:,None,None] * units("hPa"), T)
                q_sat = mpcalc.specific_humidity_from_mixing_ratio(sat_mr).metpy.dequantify()

                ffile = q.integrate("pressure") / q_sat.integrate("pressure")
                
            else:
                ffile=load_file(date+pd.Timedelta(hr,"h"),var,sim=sim,p=plev,stream=file_list)

            if len(hrs)==1:
                print(ffile)
                ffile=ffile.sel(time=date+pd.Timedelta(args.hour,"h"))
                print(ffile)
            elif hr==0:
                ffile=ffile[ffile.time.dt.hour!=0]

            day_arrs.append(ffile)
            #day_counts.append((~np.isnan(ffile.values)).astype(int))

        # rather than just stick files in a big list and calculate a mean at the end (VERY SLOW),
        # here sum the data and keep track (index level) of how many items contribute to the sum.
        # Returning the two arrays at end of loop allows exact reconstruction of linear mean from
        # multiple parallelisation loops. This is fast.
        
        #ffile=np.nansum(np.vstack(day_arrs),axis=0)
        #countf=np.nansum(np.vstack(day_counts),axis=0)
        ffile=xr.concat(day_arrs,dim="time").mean(dim="time")
        if j==0:
            print(ffile.shape)
            ds=ffile
            j+=1
        else:
            ds=xr.concat([ds,ffile],dim="date")
            print(ds.shape)

    return ds.assign_coords(date=period_seg)

#######################
# sim = simulation name string. Must correspond to one with a path specified in load_file
# var = STASH variable name (not code) present in iris list of a native grid UM file
# filelist = the "stream" in which variable is stored. One of [a,b,c,d]
# hour = option to specify mean state at a given hour. If using coarsen (recommended), redundant as code fast enough to do them all efficiently
# coarsen = coarsen from native grid to 0p5deg, 6 hourly frequency. Use this for background climatologies; don't if want to show native grid detail.

#########################################################################
parser = argparse.ArgumentParser()
parser.add_argument("-s", "--sim", required=False, default="n1280_GAL9")
parser.add_argument("-v", "--var", required=True)
parser.add_argument("-f", "--filelist", required=True)
parser.add_argument("-hr", "--hour", required=False, type=int)
parser.add_argument("-c", "--coarsen", required=False)
args = parser.parse_args()
##########################################################################

sim=args.sim
var=args.var
file_list=args.filelist

# NOTE RANGE CROP - only care about summer
period=pd.date_range("2020-06-01","2020-10-31")
try:
    plev=int(var[-3:])
    var=var[:-4]
except:
    if "plevs" in var: # This must be used for saturation_deficit
        plev=slice(100,None)
        var=var[:-6]
    else:
        plev=900

# some funny variable naming quirks in the pp files
if var=="tcw":
    var="m01s30i461"
elif var=="surface_net_downward_shortwave_flux":
    var="m01s01i202"
elif var=="precip" and sim not in ["n1280_GAL9","n1280_10km-CoMA9"]:
    var="stratiform_rainfall_flux"
elif var=="precip" and sim in ["n1280_GAL9","n1280_10km-CoMA9"]:
    var="precipitation_flux"

psize=20
p=Pool(psize)
fact=int(len(period)/psize)
out=p.map(parallelise,np.arange(psize))
out=xr.concat(out,dim="date").rename(args.var)
print(out)
out.to_netcdf(f"/gws/ssde/j25b/kscale/USERS/bmaybee/DYAMOND3/mean_states/{sim}_daily_mean_{args.var}_0p5deg.nc")
