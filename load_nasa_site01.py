"""Example CLI to inspect a NASA PGDA Site01 local window and compute routes.

Download the corresponding layers from the URLs in data/site_sample/README.md.
No network download is attempted by this script.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from lcr_o.terrain import load_nasa_site_layers,find_route,route_to_pixel_csv

p=argparse.ArgumentParser()
p.add_argument('--dem',required=True); p.add_argument('--slope',required=True); p.add_argument('--slope-sigma',required=True)
p.add_argument('--z-sigma'); p.add_argument('--count')
p.add_argument('--window',required=True,help='row_off,col_off,height,width in source GeoTIFF pixels')
p.add_argument('--start',required=True,help='start row,col in downsampled loaded window')
p.add_argument('--goal',required=True,help='goal row,col in downsampled loaded window')
p.add_argument('--max-dimension',type=int,default=220); p.add_argument('--max-slope',type=float,default=15.0)
p.add_argument('--rms-buffer-factor',type=float,default=1.0,help='Engineering multiplier on the NASA slope RMS-error layer; not a confidence probability')
p.add_argument('--out',default='nasa_site01_route')
a=p.parse_args()
window=tuple(int(x) for x in a.window.split(',')); start=tuple(int(x) for x in a.start.split(',')); goal=tuple(int(x) for x in a.goal.split(','))
terrain=load_nasa_site_layers(a.dem,a.slope,a.slope_sigma,a.z_sigma,a.count,window,max_dimension=a.max_dimension)
rows=[]
for mode in ['distance_nominal','confidence_shortest','confidence_priority']:
    try:
        route=find_route(terrain,start,goal,mode=mode,max_slope_deg=a.max_slope,rms_buffer_factor=a.rms_buffer_factor)
        route_to_pixel_csv(terrain,route,Path(a.out+f'_{mode}.csv'))
        rows.append({k:v for k,v in route.items() if k!='path_rc'})
    except RuntimeError as e:
        rows.append({'route_id':mode,'status':str(e)})
pd.DataFrame(rows).to_csv(a.out+'_metrics.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print('Source:',terrain.source_name,'CRS:',terrain.crs,'shape:',terrain.shape)
