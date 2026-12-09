from utils import *


# AEJ domain crops happen inside load_file

def parallelise(idx):
    period_seg=period[idx*fact:(idx+1)*fact]

    aej_lats=[]
    aej_strengths=[]
    for date in period_seg:
        print(date)
            
        for hr in [0,12]: # native UM files cover 12hr periods
            u=load_file(date+pd.Timedelta(hr,"h"),"x_wind",p=slice(600,800),sim=sim,stream="c"
                       ).sel(longitude=slice(-20,15)).mean(dim="longitude").min(dim="pressure")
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