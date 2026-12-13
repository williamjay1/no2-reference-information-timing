"""Rebuild the device-level rule and its external results offline."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil,subprocess,sys,tempfile
from collections import Counter
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
ext=root/'individual_external';ind=root/'individual';engine=root.parent/'external_calibration'/'engine'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def launch(args):subprocess.run([sys.executable,'-B',*map(str,args)],check=True)
def equal(a,b):
    if a.read_bytes()==b.read_bytes():return
    fn=pd.read_csv if a.suffix=='.csv' else pd.read_parquet
    pd.testing.assert_frame_equal(fn(a),fn(b))
def restore_california(hourly,base):
    sys.path.insert(0,str(engine));import packed_replay
    data=packed_replay.replay.normalized_input(pd.read_parquet(hourly))
    unit='California_MetaSense';H=pd.Timedelta(hours=1)
    reg=pd.read_csv(base/'short/forecasts.csv')
    q=reg[(reg.study==unit)&(reg.kind=='first_move')].sort_values('physical_id')
    heads=[]
    for row in q.itertuples():
        start=pd.Timestamp(row.source_start)
        heads.append(data[(data.physical_id==row.physical_id)&(data.site==row.origin)&(data.deployment_start==start)&(data.time<start+336*H)])
    path=base/'batches/california/short/prefix.parquet';path.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(heads).to_parquet(path,index=False)
    reg=data.groupby(['physical_id','site','deployment_start'],as_index=False).time.max().rename(columns={'time':'end'})
    ok=reg[reg.end>=reg.deployment_start+408*H].sort_values(['deployment_start','end'],ascending=[True,False]).drop_duplicates('physical_id')
    head=data.merge(ok[['physical_id','site','deployment_start']],validate='many_to_one')
    head=head[head.time<head.deployment_start+336*H]
    head.to_parquet(base/'peer_prefixes/California_MetaSense.parquet',index=False)
def run():
    global ext
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--montale',action='store_true',help='Independently repeat the two-device Florence/Montale study');ap.add_argument('--california',type=Path,help='Locally rebuilt MetaSense hourly.parquet');a=ap.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    from verify_individual_tables import verify
    if a.montale:ext=root/'montale_external'
    else:
        if a.california is None:ap.error('--california is required for the four-archive replication')
        verify(ext)
    original_ext=ext
    work=out/'reconstructed_inputs'
    shutil.copytree(original_ext,work)
    california=None if a.montale else a.california.resolve()
    panels_meta=pd.read_csv(work/'panels_portable.csv')
    if not a.montale:
        assert h(california)==panels_meta.set_index('study').loc['California_MetaSense','sha256']
        restore_california(california,work)
    model=out/'model';issued=out/'issued'
    dev=sorted((root/'tests/batches').glob('*/short/prefix.parquet'))
    test=sorted((work/'peer_prefixes').glob('*.parquet'))
    launch([ind/'forecast.py','fit_development','--prefix',*dev,'--outcomes',root/'tests/transport_controls_field/devices.csv','--out',model])
    assert json.loads((model/'weights.json').read_text())==json.loads((ind/'frozen/weights.json').read_text())
    launch([ind/'forecast.py','issue','--prefix',*test,'--forecasts',ext/'short/forecasts.csv','--model',model,'--out',issued])
    sealed=ext/'individual_signed/issued.csv';equal(issued/'issued.csv',sealed)
    print('External rule and signed forecasts reproduced',flush=True)
    panels=pd.read_csv(ext/'panels_portable.csv')
    for row in panels.itertuples():assert h(california if row.study=='California_MetaSense' else ext/row.path)==row.sha256
    panel=panels.copy();panel['path']=[str(california if row.study=='California_MetaSense' else (ext/row.path).resolve()) for row in panels.itertuples()]
    sys.path.insert(0,str(ext/'engine'))
    import transport,transport_controls
    with tempfile.TemporaryDirectory(dir=out) as name:
        base=Path(name)/'registered';shutil.copytree(work,base)
        panel.to_csv(base/'short/panels.csv',index=False)
        for mod,func,lock,dirname in [(transport,transport.lock,'transport_lock.json','transport_field'),(transport_controls,transport_controls.inputs,'transport_controls_lock.json','transport_controls_field')]:
            original=json.loads((ext/lock).read_text())
            assert Counter(func(work,engine).values())==Counter(original['inputs'].values()),lock
            translated=func(base,engine)
            for key in list(translated):
                p=Path(key).resolve()
                if p.is_relative_to(ext/'engine'):translated[str(base/p.relative_to(ext))]=translated.pop(key)
            original['inputs']=translated
            (base/lock).write_text(json.dumps(original,indent=2),encoding='utf8')
            target=out/dirname
            launch([base/'engine'/(mod.__name__+'.py'),'run','--tests',base,'--engine',engine,'--out',target])
            for f in target.iterdir():
                if f.suffix in ['.csv','.parquet']:equal(f,ext/dirname/f.name)
            print(dirname,'all outcome data reproduced',flush=True)
        spec=importlib.util.spec_from_file_location('external_benefit_audit',ext/'score_external.py')
        score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)
        if a.montale:
            import contextlib,io
            with contextlib.redirect_stdout(io.StringIO()):score.main(base)
        else:score.main(base)
        if a.montale:
            # One station and two concordant responders do not estimate uncertainty or discrimination.
            for name in ('deployment_value.csv','performance.csv','stations.csv'):
                (base/'evaluation'/name).unlink(missing_ok=True)
        shutil.copytree(base/'evaluation',out/'evaluation')
        for f in (out/'evaluation').glob('*.csv'):equal(f,ext/'evaluation'/f.name)
        print('Both individual decisions and station controls reproduced' if a.montale else 'All issued-device decisions, cluster intervals and station controls reproduced',flush=True)
if __name__=='__main__':run()
