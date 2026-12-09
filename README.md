Code base for paper (currently under review in *JAMES*) "*Dynamics of East Atlantic vortex populations in global km-scale models*". Paper preprint publicly available on [arXiv](https://arxiv.org/abs/2604.26875).

Note that the code calls data which is available for UK JASMIN facility users on shared gws disks. This data can be made available via Globus.

**Notebooks**:
  - paper_plots.ipynb: used to make most of the final paper figures, and a few extra bonus ones. Valid for 2nd revision version of manuscript, post reviews.
  - correlation_analyses.ipynb: autocorrelation analysis of vortex - MCS/environmental interactions and evolution of vortex circulations.
  - AEW_track_analysis.ipynb: AEW distribution plots in Supporting Information, plus some extra bonus analysis of the AEW tracks

**Scripts** - note these rely heavily on serial parallel computation via multiprocessing Pool:
  - ERA5_vortex_tables.py: loads TRACK data for ERA5 vortex seeds, with update routines for adding environmental and MCS sampling
  - get_aej_record.py: calculates AEJ index of Klotzbach et al, GRL (2025).
  - get_daily_mean_states.py: calculates daily mean state, at 0.5deg, for each grid point in East Atlantic study region throughout JJASO
  - get_mean_state.py: calculates monthly mean states from native grid MetUM DY3 simulation data over East Atlantic study region
  - simpleTrack_table_reformat.py: reformats the tables that come out of the simpleTrack implementation used in Maybee et al, QJRMS (2025), making them bit more tractable for analysis
  - TRACK_vortex_tables.py: loads TRACK data and adds geometry via computation of contour footprints. Then update options for calculation of circulation budget terms, thermodynamic means, heating profiles, etc
  - utils.py: modules required and shared functions (eg load_file). Huracanpy, iris and multiprocessing are important dependencies here.
  - vortex_contour_calcs.py: calculation of circulation budgets and contour means used in TRACK_vortex_tables.py
  - vortex_env_sampling: sampling routines for seed vortex (or AEW) neighbourhoods: AEW overlaps, environmental fields, MCS interactions etc
  - slurm_mean_state: slurm queue submission for get_mean_state.py
  - slurm_vortices: slurm queue submission for slurm_vortices 

**Data**: vortex, MCS and AEJ records are available in Tables. Copies of paper figures in Paper_figs
