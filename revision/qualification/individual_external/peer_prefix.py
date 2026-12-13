"""All first commissioned clients as potential source peers, including permanently resident hardware."""
from pathlib import Path
import hashlib,json,sys
from datetime import datetime,timezone
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'tests'))
import secondary
H=pd.Timedelta(hours=1)
out=R/'peer_prefixes';out.mkdir(exist_ok=True)
rec=[]
for p in pd.read_csv(R/'short/panels.csv').itertuples():
    a=secondary.configure(secondary.ENGINE).normalized_input(pd.read_parquet(p.path))
    v=a.groupby(['physical_id','site','deployment_start'],as_index=False).time.max().rename(columns={'time':'end'})
    elig=v[v.end>=v.deployment_start+408*H].sort_values(['deployment_start','end'],ascending=[True,False]).drop_duplicates('physical_id')
    head=a.merge(elig[['physical_id','site','deployment_start']],validate='many_to_one')
    head=head[head.time<head.deployment_start+336*H]
    q=out/(p.study+'.parquet');head.to_parquet(q,index=False)
    rec.append(dict(study=p.study,units=int(head.physical_id.nunique()),path=str(q),sha256=hashlib.sha256(q.read_bytes()).hexdigest()))
(out/'seal.json').write_text(json.dumps(dict(issued=datetime.now(timezone.utc).isoformat(),files=rec),indent=2))
