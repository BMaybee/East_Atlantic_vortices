from utils import *

#indir="/gws/ssde/j25b/kscale/USERS/aaaslam/data/short_runs/SUMMER/NOAA/track_outputs/"
outdir="/gws/ssde/j25b/kscale/USERS/bmaybee/simpleTrack_MCS_outputs/"
indir=outdir

sim=sys.argv[1]

def parallelise(year):
    #ffile=glob.glob(indir+f"*rain*{year}*.csv")[0] # ERA5
    ffile = indir+f"dyamond3_{sim}_ea-waf_MCS_tracks_rain.csv"
    
    df=pd.read_csv(ffile)
    df["start_time"]=pd.to_datetime(df.start_time)
    
    tab=[]
    for i in range(len(df)):
        if i%100==0:
            print(year,i)
        storm=df.iloc[i]
        startT,stormID=storm.start_time,storm.storm_id
        for hr in range(int((df.shape[1] - 4)/12)):
            part=storm.filter(regex="%03d"%hr)[:12].dropna()  #factor here is to ensure don't get any leakage of later hours when trying to isolate unique tstep
            if len(part)==0:
                continue
            cols=[]
            for var in part.index:
                cols.append("".join([x for x in var.split("_")[:-1]]))
            part.index=cols
            part["time"]=startT+pd.Timedelta(hr,"h")
            part["storm_id"]=stormID
            tab.append(pd.concat([part[-2:],part[:-2]]))
    
    tab=pd.concat(tab,axis=1).T
    #tab.to_csv(outdir+ffile.split("/")[-1][:-4]+"_reformat.csv",index=False)
    tab.to_csv(ffile[:-4]+"_reformat.csv",index=False)
    
parallelise(2020)
#p=Pool(10)
#p.map(parallelise,np.arange(2015,2025))