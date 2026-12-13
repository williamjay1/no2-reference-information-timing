"""Construct a replay input from registered MetaSense board visits and EPA AirData.

Usage: python prepare_california.py --raw DOWNLOADED_ARCHIVES --out WORK_DIR
Data usage terms remain those of the source archives.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import re
import zipfile

import numpy as np
import openpyxl
import pandas as pd

STATIONS = {'Donovan': (73, 1014), 'El Cajon': (73, 1022), 'Shafter': (29, 6001)}
STUDY = 'California_MetaSense'


def register(raw):
    ws = openpyxl.load_workbook(raw/'Deployment Configuration.xlsx', read_only=True, data_only=True).active
    plan = {}
    for row in ws.values:
        head = str(row[0]) if row else ''
        if head.startswith('External Box '):
            box = int(head.split()[-1])
            plan[box] = {'stays': [], 'boards': []}
        elif head.startswith('Loc '):
            t0, t1 = (pd.Timestamp(value, tz='America/Los_Angeles').tz_convert('UTC') for value in row[2:4])
            r = 0 if head == 'Loc 0' else 1 + sum(s[0]>0 for s in plan[box]['stays'])
            plan[box]['stays'].append((r, row[1].strip(), t0, t1))
        elif head.startswith('AQ Monitor'):
            plan[box]['boards'].append((int(row[1]), str(row[6]).strip().lower()))
    records=[]
    for box, roster in plan.items():
        for r, site, start, end in roster['stays']:
            for board, mac in roster['boards']:
                records.append(dict(box=box, round=r, site=site, start=start, end=end, board=board, mac=mac))
    assert len(records)==39 and len({r['mac'] for r in records})==9
    return records


def references(raw):
    stations={pair: site for site,pair in STATIONS.items()}
    keep=['State Code','County Code','Site Num','Parameter Code','POC','Latitude','Longitude',
          'Date GMT','Time GMT','Sample Measurement','Units of Measure','Qualifier','Method Type','Method Code','Method Name']
    tables=[]
    for year in (2017,2018):
        for frame in pd.read_csv(raw/f'hourly_42602_{year}.zip', usecols=keep, chunksize=250000, low_memory=False):
            s=frame[frame['State Code'].eq(6) & frame['Parameter Code'].eq(42602)]
            for pair, site in stations.items():
                t=s[s['County Code'].eq(pair[0]) & s['Site Num'].eq(pair[1])].copy()
                if len(t):
                    t['site']=site
                    tables.append(t)
    frame=pd.concat(tables,ignore_index=True)
    inventory=frame.groupby(['site','County Code','Site Num','POC','Latitude','Longitude','Method Type','Method Code','Method Name','Units of Measure'],dropna=False).size().reset_index(name='national_release_rows')
    t=frame[frame['POC'].eq(1)].copy()
    assert set(t.site)==set(STATIONS) and set(t['Units of Measure'])=={'Parts per billion'}
    t['time']=pd.to_datetime(t['Date GMT']+' '+t['Time GMT'],utc=True)+pd.Timedelta(hours=1)
    t=t.rename(columns={'Sample Measurement':'y'})
    assert not t.duplicated(['site','time']).any()
    return t[['site','time','y']],inventory


def sensor_stay(row, raw):
    board=row['board']
    site=row['site']
    r=row['round']
    start,end=row['start'],row['end']
    # One timestamp per UTC right edge. Keep the end-edge hour with only its in-stay minutes.
    first=start.ceil('h')
    grid=pd.DataFrame({'time':pd.date_range(first,end.ceil('h'),freq='h')})
    audit=dict(source_rows=0,foreign_identity_rows=0,invalid_clock_rows=0,outside_visit_rows=0,duplicate_seconds_rows=0,
               source_file='',minutes_threshold=45)
    if r:
        zname=f"{site.replace(' ','_')}_Round{r}.zip"
        with zipfile.ZipFile(raw/zname) as z:
            names=[n for n in z.namelist() if not n.startswith('__MACOSX') and re.search(rf'(?:^|/)Board{board}_[^/]+\.csv$',n,re.I)]
            assert len(names)==1, (zname,board,names)
            audit['source_file']=zname+'::'+names[0]
            cols=['SensorMAC','Ts','No2AmV','No2WmV','Pres_cT','Hum_pc']
            with z.open(names[0]) as source:
                a=pd.read_csv(source,usecols=cols,dtype={'SensorMAC':'string'},low_memory=False)
        audit['source_rows']=len(a)
        good=a.SensorMAC.str.strip().str.lower().eq(row['mac']).fillna(False)
        audit['foreign_identity_rows']=int((~good).sum())
        a=a[good].drop(columns='SensorMAC').apply(pd.to_numeric,errors='coerce')
        audit['invalid_clock_rows']=int(a.Ts.isna().sum())
        a=a.dropna(subset=['Ts'])
        inside=a.Ts.between(start.timestamp(),end.timestamp(),inclusive='left')
        audit['outside_visit_rows']=int((~inside).sum())
        a=a[inside]
        ok=a.No2AmV.between(0,5000) & a.No2WmV.between(0,5000)
        ok &= a.Pres_cT.isna() | a.Pres_cT.between(-40,60)
        a['x']=(a.No2AmV-a.No2WmV).where(ok)
        a['T']=a.Pres_cT.where(a.Pres_cT.between(-40,60))
        a['RH']=a.Hum_pc.where(a.Hum_pc.between(0,100))
        channels=['x','T','RH']
        audit['duplicate_seconds_rows']=int(a.duplicated('Ts').sum())
        second=a.groupby('Ts')[channels].mean()
        minute=second.groupby(np.floor(second.index.to_numpy()/60).astype('int64')).mean()
        hourly=minute.groupby(minute.index//60)
        v=hourly.mean().where(hourly.count()>=45)
        v['time']=pd.to_datetime(v.index*3600+3600,unit='s',utc=True)
        grid=grid.merge(v.reset_index(drop=True),how='left',on='time',validate='one_to_one')
    else:
        for k in ['x','T','RH']: grid[k]=np.nan
    grid['study']=STUDY
    grid['site']=site
    grid['instrument']=f'Board{board}'
    grid['physical_id']=STUDY+'::'+grid.instrument
    grid['hardware_id']=row['mac']
    grid['deployment']=f'Round{r}'
    grid['deployment_start']=first
    grid['unit']='ppb'
    grid['family']='MetaSense'
    return grid,dict(**row,**audit,grid_hours=len(grid))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    roster=register(args.raw)
    ma=pd.DataFrame(roster); ma.to_csv(args.out/'registration.csv',index=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(sensor_stay,row,args.raw) for row in roster]
        ref,inventory=references(args.raw)
        inventory.to_csv(args.out/'aqs_station_inventory.csv',index=False)
        results=[f.result() for f in futures]
    grid=pd.concat([a for a,b in results],ignore_index=True)
    grid=grid.merge(ref,how='left',on=['site','time'],validate='many_to_one')
    grid=grid[['study','site','instrument','physical_id','hardware_id','deployment','deployment_start','time','x','y','T','RH','unit','family']].sort_values(['site','instrument','deployment_start','time'],ignore_index=True)
    audit=pd.DataFrame([b for a,b in results])
    audit['instrument']='Board'+audit.board.astype(str)
    audit['deployment']='Round'+audit['round'].astype(str)
    grid['valid_pair']=grid.x.notna() & grid.y.notna()
    age=(grid.time-grid.deployment_start).dt.total_seconds()/3600
    grid['first336_pair']=grid.valid_pair & age.lt(336)
    grid['later_pair']=grid.valid_pair & age.ge(336)
    quantities=grid.groupby(['site','instrument','deployment'],as_index=False).agg(valid_pairs=('valid_pair','sum'),first336_pairs=('first336_pair','sum'),after336_pairs=('later_pair','sum'),x_hours=('x','count'),y_hours=('y','count'))
    audit=audit.merge(quantities,on=['site','instrument','deployment'],validate='one_to_one')
    audit.to_csv(args.out/'california_coverage.csv',index=False)
    grid.drop(columns=['valid_pair','first336_pair','later_pair'],inplace=True)
    assert grid.hardware_id.nunique()==9 and not grid.duplicated(['instrument','deployment','time']).any()
    grid.to_parquet(args.out/'hourly.parquet',index=False)
    print(inventory.to_string(index=False))
    print(audit[['site','instrument','deployment','first336_pairs','after336_pairs']].sort_values(['instrument','deployment']).to_string(index=False))
    print(len(grid),len(audit),int(audit.valid_pairs.sum()))

if __name__=='__main__':
    main()


