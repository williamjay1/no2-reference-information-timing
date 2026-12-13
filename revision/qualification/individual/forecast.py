"""Prearrival device prediction from a source 336-hour projection and the scheduled move metadata."""
from __future__ import annotations
import argparse,hashlib,json,sys,warnings
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
FILE=Path(__file__).resolve()
H=pd.Timedelta(hours=1)
PHYS=['beyond_clock','bias_shift','slope_change']
CTX=['phase_sin','phase_cos','age_log']
TASKS={'timing':'P','update':'shared_offset'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ts(t):return pd.to_datetime(t,utc=True,format='mixed').dt.tz_localize(None)
def quantile_range(x):
    q=np.nanquantile(x,[.1,.9]);return float(q[1]-q[0])
def signed_log(x,y):
    return float(np.clip(np.log(max(x,1e-8)/max(y,1e-8)),-np.log(4.),np.log(4.)))
def feature_channel(g,st):
    grid=pd.date_range(st,periods=336,freq='h')
    if g.time.min()<st or g.time.max()>grid[-1]:raise ValueError('Only source hours 0 through 335 are permitted')
    a=g.set_index('time').reindex(grid);x=a[['x','T','RH']].to_numpy(dtype=float,copy=True);y=a.y.to_numpy(float)
    pair=np.isfinite(x[:,0])&np.isfinite(y);ok1=pair[:168];ok2=pair[168:]
    if min(ok1.sum(),ok2.sum())<72:return
    def slope(xx,yy):
        d=xx-np.mean(xx);return float(np.dot(d,yy-yy.mean())/max(np.dot(d,d),1e-12))
    def ridge(X,y):
        p=np.eye(X.shape[1]);p[0,0]=.01;return np.linalg.solve(X.T@X+p,X.T@y)
    raw=x[:,0].copy()
    center=np.nanmedian(raw[:168]);span=max(8*1.4826*np.nanmedian(np.abs(raw[:168]-center)),30)
    x[:,0]=np.clip(raw,center-span,center+span)
    med=np.nanmedian(x[:168],axis=0);med=np.where(np.isfinite(med),med,0)
    sd=np.nanstd(x[:168],axis=0);sd=np.maximum(np.where(np.isfinite(sd),sd,1),[1.,1.,5.])
    features=np.c_[np.ones(336),(np.where(np.isfinite(x),x,med)-med)/sd]
    ang=np.asarray(grid.hour)*2*np.pi/24
    clk=np.c_[np.ones(336),np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang)]
    e=features[168:][ok2]@ridge(features[:168][ok1],y[:168][ok1])-y[168:][ok2]
    c=clk[168:][ok2]@ridge(clk[:168][ok1],y[:168][ok1])-y[168:][ok2]
    yr=quantile_range(y[pair]);xr=quantile_range(raw[pair])
    if yr<=1e-8 or xr<=1e-8:return
    b1=slope(raw[:168][ok1],y[:168][ok1]);b2=slope(raw[168:][ok2],y[168:][ok2])
    return [signed_log(np.sqrt(np.mean(c*c)),np.sqrt(np.mean(e*e))),min(3,abs(float(np.median(e)))/yr),min(3,abs(b2-b1)*xr/yr)]
def source_features(paths):
    rows=[]
    for path in paths:
        g=pd.read_parquet(path,columns=['study','physical_id','site','deployment_start','deployment','time','x','T','RH','y'])
        for k in ['time','deployment_start']:g[k]=ts(g[k])
        if ((g.time-g.deployment_start)/H).max()>335:raise ValueError('Refusing extended field data')
        for (study,pid,site,st),s in g.groupby(['study','physical_id','site','deployment_start']):
            vals=[v for _,ch in s.groupby('deployment') if (v:=feature_channel(ch,st)) is not None]
            features=np.median(vals,axis=0) if vals else np.full(3,np.nan)
            rows.append(dict(study=study,physical_id=str(pid),origin=site,source_start=st,**dict(zip(PHYS,features))))
    x=pd.DataFrame(rows)
    if x.duplicated(['study','physical_id']).any():raise ValueError('Nonunique physical source')
    return x
def attach(f,prefixes):
    f=f.copy()
    if 'forecast_row' not in f:f['forecast_row']=np.arange(len(f))
    for k in ['target_start','source_start','issue']:f[k]=ts(f[k])
    for k in ['study','physical_id','site','origin']:f[k]=f[k].astype(str)
    f=f[f.kind.isin(['first_move','later_move'])].copy()
    if (f.issue>f.target_start).any():raise ValueError('Prearrival metadata contains a future issue')
    x=source_features(prefixes);z=f.merge(x,on=['study','physical_id','origin','source_start'],how='left',validate='many_to_one')
    for k in PHYS:z['peer_'+k]=np.nan
    npeer=[];own=[]
    for ei,r in z.iterrows():
        completed=str(r.get('origin_completed',True)).lower() in ('true','1','1.0')
        okay=completed and r.source_start+408*H<=r.target_start and r[PHYS].notna().all()
        own.append(bool(okay))
        peer=x[(x.study==r.study)&(x.origin==r.origin)&(x.physical_id!=r.physical_id)&((x.source_start-r.source_start).abs()<=7*24*H)&(x.source_start+408*H<=r.target_start)].dropna(subset=PHYS)
        if len(peer):z.loc[ei,['peer_'+k for k in PHYS]]=peer[PHYS].median().to_numpy()
        npeer.append(len(peer))
    z['computed_features']=own;z['peer_count']=npeer
    d=z.target_start+pd.Timedelta(days=17.5);a=2*np.pi*(d.dt.dayofyear-1)/365.25
    z['phase_sin']=np.sin(a);z['phase_cos']=np.cos(a)
    z['age_log']=np.log1p(((z.target_start-z.source_start)/pd.Timedelta(days=1)-14).clip(lower=0))
    z['dest_key']=z.study+'::'+z.site
    return z
def robust(a):
    med=np.nanmedian(a,axis=0);scale=(np.nanquantile(a,.75,axis=0)-np.nanquantile(a,.25,axis=0))/1.349
    sd=np.nanstd(a,axis=0);scale=np.where(scale>1e-8,scale,np.where(sd>1e-8,sd,1.))
    return med,scale
def standardized(vals,med,scale):
    return np.clip((vals-np.asarray(med))/np.asarray(scale),-3,3)
def weighted_center(A,w):return np.average(A,weights=w,axis=0)
def fit_ridge(X,y,w,intercept=True):
    if intercept:
        a=weighted_center(X,w);b=weighted_center(y,w);Z=X-a;yy=y-b
    else:a=np.zeros(X.shape[1]);b=0;Z=X;yy=y
    coef=np.linalg.solve(Z.T@(w[:,None]*Z)+.25*w.sum()*np.eye(X.shape[1]),Z.T@(w*yy))
    return float(b-a@coef),coef
def within(values,groups,w):
    out=np.zeros(values.shape)
    for k in np.unique(groups):
        mask=groups==k;out[mask]=values[mask]-weighted_center(values[mask],w[mask])
    return out
def relative(z,pop):
    peers=z[['peer_'+k for k in PHYS]].to_numpy(float)
    return z[PHYS].to_numpy(float)-np.where(np.isfinite(peers),peers,pop)
def fit(z):
    if not len(z):return
    z=z.reset_index(drop=True);eligible=z.computed_features.to_numpy(bool);wc=1/z.groupby(['study','physical_id']).physical_id.transform('size').to_numpy()
    cx=z[CTX].to_numpy();cmed,cscale=robust(cx);X=standardized(cx,cmed,cscale)
    if eligible.any():
        pop=np.nanmedian(z.loc[eligible,PHYS].to_numpy(float),axis=0);raw=relative(z,pop);pmed,pscale=robust(raw[eligible]);Z=standardized(raw,pmed,pscale)
    else:
        pop=np.zeros(3);pmed=np.zeros(3);pscale=np.ones(3);Z=np.zeros((len(z),3))
    state=dict(context_median=cmed.tolist(),context_scale=cscale.tolist(),source_median=pop.tolist(),physical_median=pmed.tolist(),physical_scale=pscale.tolist(),tasks={})
    for k,base in TASKS.items():
        y=np.clip(np.log(z['RMSE_'+base].to_numpy()/z.RMSE_D.to_numpy()),-np.log(4),np.log(4))
        b,coef=fit_ridge(X,y,wc);resid=y-(b+X@coef)
        bcoef=np.zeros(3)
        if eligible.any():
            use=z[eligible];groups=use.dest_key.to_numpy();w=wc[eligible]
            ZZ=within(Z[eligible],groups,w);yy=within(resid[eligible],groups,w)
            _,bcoef=fit_ridge(ZZ,yy,w,False)
        state['tasks'][k]=dict(intercept=b,context=coef.tolist(),physical=bcoef.tolist(),seen_site_means={site:float(weighted_center(y[sel],wc[sel])) for site,sel in ((s,(z.dest_key==s).to_numpy()) for s in z.dest_key.unique())})
    return state
def predict(z,m):
    out=z.copy()
    X=standardized(z[CTX].to_numpy(float),m['context_median'],m['context_scale'])
    Z=standardized(relative(z,m['source_median']),m['physical_median'],m['physical_scale'])
    for k,pr in m['tasks'].items():
        ctx=pr['intercept']+X@np.array(pr['context']);effect=np.where(z.computed_features,Z@np.array(pr['physical']),0.)
        out[k+'_context']=ctx;out[k+'_personal']=effect;out[k+'_score']=ctx+effect
        out[k+'_site_mean']=out.dest_key.map(pr['seen_site_means']).fillna(pd.Series(ctx,index=out.index))
        out[k+'_choose_D']=out[k+'_score']>0
    return out
def metrics(z,mode):
    rows=[]
    for k,base in TASKS.items():
        truth=z['RMSE_'+base]>z.RMSE_D
        refs=[('personal',z[k+'_score']),('context',z[k+'_context']),('site_mean',z[k+'_site_mean']),('always_D',pd.Series(np.ones(len(z)),index=z.index)),('always_comparator',pd.Series(np.zeros(len(z)),index=z.index))]
        if k=='timing':refs.append(('old',z.score.fillna(0)))
        for rule,s in refs:
            hat=s>0;tp=int((hat&truth).sum());fp=int((hat&~truth).sum());tn=int((~hat&~truth).sum());fn=int((~hat&truth).sum())
            se=tp/(tp+fn) if tp+fn else np.nan;sp=tn/(tn+fp) if tn+fp else np.nan
            within_scores=[];sameday=[]
            for _,g in z.groupby('dest_key'):
                pos=g.index[truth[g.index]];neg=g.index[~truth[g.index]]
                for i in pos:
                    for j in neg:
                        if z.loc[i,'physical_id']==z.loc[j,'physical_id']:continue
                        val=float(s.loc[i]>s.loc[j])+.5*float(s.loc[i]==s.loc[j]);within_scores.append(val)
                        if abs(z.loc[i,'target_start']-z.loc[j,'target_start'])<=24*H:sameday.append(val)
            sel=np.where(hat,z.RMSE_D,z['RMSE_'+base]);uni=z.unit.nunique()==1
            rows.append(dict(test=mode,task=k,rule=rule,n=len(z),benefit=int(truth.sum()),predicted=int(hat.sum()),TP=tp,FP=fp,FN=fn,TN=tn,BA=(se+sp)/2,AUC=roc_auc_score(truth,s) if truth.nunique()==2 else np.nan,within_site_AUC=np.mean(within_scores) if within_scores else np.nan,within_pairs=len(within_scores),within_24h_AUC=np.mean(sameday) if sameday else np.nan,within_24h_pairs=len(sameday),RMSE_selected=np.mean(sel) if uni else np.nan,unit=z.unit.iloc[0] if uni else 'mixed'))
    return rows
def development(a):
    f=pd.read_csv(a.outcomes,dtype={'physical_id':str});good=f.evaluable.astype(str).str.lower()=='true'
    z=attach(f[good],a.prefix);m=fit(z);out=a.out;out.mkdir(parents=True,exist_ok=False)
    def oof(key,embargo):
        vv=[]
        for val,test in z.groupby(key):
            train=z[z[key]!=val]
            if embargo:train=train[~train.physical_id.isin(test.physical_id)]
            if not len(train):continue
            pred=predict(test,fit(train));pred['training_episodes']=len(train);vv.append(pred)
        return pd.concat(vv,ignore_index=True)
    modes={'training':predict(z,m),'leave_serial_out':oof('physical_id',False),'leave_site_serial_out':oof('dest_key',True)}
    rows=[]
    for label,q in modes.items():
        q.to_csv(out/(label+'.csv'),index=False)
        for kind,g in [('both',q)]+list(q.groupby('kind')):rows.extend(metrics(g,label+'_'+kind))
    pd.DataFrame(rows).to_csv(out/'development_performance.csv',index=False)
    (out/'weights.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    files=[FILE,FILE.parent/'design.md',out/'weights.json',a.outcomes]+a.prefix
    (out/'freeze.json').write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),hashes={str(p.resolve()):sha(p) for p in files},training_episodes=len(z),training_serials=z.physical_id.nunique(),eligible_physical=int(z.computed_features.sum()),threshold=0.,reduction='log comparator RMSE / full H240 RMSE'),indent=2),encoding='utf8')
def issue(a):
    s=json.loads((a.model/'freeze.json').read_text(encoding='utf8'))
    for p in [FILE,FILE.parent/'design.md',a.model/'weights.json']:
        if sha(p)!=s['hashes'][str(p.resolve())]:raise ValueError('Frozen model or rule altered')
    f=pd.read_csv(a.forecasts,dtype={'physical_id':str});z=attach(f,a.prefix)
    if z[z.kind=='first_move'].duplicated(['study','physical_id']).any():raise ValueError('More than one first transfer per serial')
    pred=predict(z,json.loads((a.model/'weights.json').read_text(encoding='utf8')))
    out=a.out;out.mkdir(parents=True,exist_ok=False);pred.to_csv(out/'issued.csv',index=False)
    docs=[a.forecasts,*a.prefix,a.model/'freeze.json',out/'issued.csv']
    (out/'receipt.json').write_text(json.dumps(dict(issued_utc=datetime.now(timezone.utc).isoformat(),first_transfers=int((pred.kind=='first_move').sum()),later_transfers=int((pred.kind=='later_move').sum()),hashed={str(p.resolve()):sha(p) for p in docs}),indent=2),encoding='utf8')
def main():
    p=argparse.ArgumentParser(description=__doc__);op=p.add_subparsers(dest='mode',required=True)
    for n in ['fit_development','issue']:
        d=op.add_parser(n);d.add_argument('--prefix',nargs='+',type=Path,required=True);d.add_argument('--out',type=Path,required=True)
        if n=='fit_development':d.add_argument('--outcomes',type=Path,required=True)
        else:d.add_argument('--model',type=Path,required=True);d.add_argument('--forecasts',type=Path,required=True)
    a=p.parse_args();development(a) if a.mode=='fit_development' else issue(a)
if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);main()


