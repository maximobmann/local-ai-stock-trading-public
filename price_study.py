"""Local research only. Use the exact archived pre-2025 price snapshot and annual expanding windows."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='3'
import json, hashlib, time, ctypes
from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
import train as t

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'runs'/'20261221-221811'
NAMES=sorted(t.SECTOR)
MODELS=['ridge','relative','robust','shallow','blend']
H=5
COST=.002
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

def note(folder,trial,**kwargs):
    row=dict(run=folder.name,trial=trial,time=datetime.now().isoformat(timespec='seconds'),**kwargs)
    with (ROOT/'runs/register.jsonl').open('a',encoding='utf8') as fp:
        print(json.dumps(row),file=fp)
    print(trial,str(kwargs)[:220],flush=True)

def load():
    src=BASE/'prices.parquet'
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest==json.loads((BASE/'run.json').read_text())['prices_sha256']
    p=pd.read_parquet(src,filters=[('date','<',t.HOLDOUT)])
    assert p.date.max()<t.HOLDOUT and not p.duplicated(['symbol','date']).any()
    return p,digest

def make_table(prices,h=5):
    tab,op=t.build_table(prices)
    close=prices.pivot(index='date',columns='symbol',values='adj_close')
    vol=prices.pivot(index='date',columns='symbol',values='volume')
    ret=close.pct_change()
    market=ret.SPY
    extra={}
    for length in (2,5,10,20,60,120,252):
        change=close.pct_change(length)
        extra[f'x{length}']=change.sub(change.SPY,axis=0)
    extra['momentum']=close.shift(20)/close.shift(252)-1
    extra['overnight5']=(op/close.shift()-1).rolling(5).mean()
    extra['intraday5']=(close/op-1).rolling(5).mean()
    extra['draw']=close/close.rolling(120).max()-1
    extra['turnover']=np.log(vol.rolling(5).mean()/vol.rolling(60).mean())
    extra['beta']=ret.rolling(60).cov(market).div(market.rolling(60).var(),axis=0)
    extra['volchange']=ret.rolling(10).std()/ret.rolling(60).std()
    extra['residual']=ret.sub(extra['beta'].shift().mul(market,axis=0)).rolling(5).sum()
    extra['risk']=ret.ewm(span=40,adjust=False).std().clip(lower=.003)*np.sqrt(h)
    for n in ['x2','x5','x20','x60','momentum','x252','beta','draw','volchange','turnover','residual','overnight5','intraday5']:
        extra['pct_'+n]=extra[n][NAMES].rank(axis=1,pct=True)
    extra['y']=op.shift(-1-h)/op.shift(-1)-1
    extra['exit2']=op.shift(-2-h)/op.shift(-2)-1
    ex=pd.concat({k:v[NAMES].stack(future_stack=True) for k,v in extra.items()},axis=1).reset_index()
    frame=tab.merge(ex,on=['date','symbol'],validate='one_to_one')
    frame['market_vol']=frame.date.map(market.rolling(20).std())
    frame['market_20']=frame.date.map(close.SPY.pct_change(20))
    frame['breadth']=frame.date.map((ret[NAMES]>0).mean(axis=1).rolling(5).mean())
    frame['target']=frame.pop('y')
    frame['exit_date']=frame.date.map(pd.Series(op.index,index=op.index).shift(-h-1))
    frame=frame.dropna(subset=[k for k in frame if k!='exit2']).copy()
    assert frame.exit_date.max()<t.HOLDOUT and frame.groupby('date').size().eq(len(NAMES)).all()
    assert (frame.date < frame.exit_date).all()
    return frame.reset_index(drop=True),op,close

def fit(f):
    features=[k for k in f if k.startswith('pct_')]
    riskcols=features+['market_vol','market_20','breadth','risk','gap','x10','rel1','rel20','volchange']
    residual=f.target-f.groupby('date').target.transform('mean')
    relative=make_pipeline(StandardScaler(),Ridge(alpha=3000)).fit(f[features],residual.clip(-.08,.08))
    scaled=(residual/f.risk).clip(-3,3)
    robust=make_pipeline(StandardScaler(),Ridge(alpha=12000)).fit(f[features],scaled)
    tree=HistGradientBoostingRegressor(max_iter=50,learning_rate=.035,max_leaf_nodes=7,
        min_samples_leaf=250,l2_regularization=10,early_stopping=False,random_state=7)
    tree.fit(f[riskcols],scaled)
    quantile=HistGradientBoostingRegressor(max_iter=75,learning_rate=.05,max_leaf_nodes=7,
        min_samples_leaf=250,loss='quantile',quantile=.1,early_stopping=False,random_state=7)
    quantile.fit(f[riskcols],f.target/f.risk)
    return dict(features=features,riskcols=riskcols,average=float(f.target.mean()),
                relative=relative,robust=robust,shallow=tree,quantile=quantile,
                ridge=t.RETURN_MODELS['ridge']().fit(f[t.FEATURES],f.target))

def predict(m,frame):
    out=frame[['date','symbol','exit_date','exit2','target','ret60','risk','vol20']].copy()
    out['average']=m['average']
    out['ridge']=m['ridge'].predict(frame[t.FEATURES])
    for key in ['relative','robust','shallow']:
        x=frame[m['riskcols'] if key=='shallow' else m['features']]
        value=m[key].predict(x)
        if key!='relative':
            value=value*frame.risk.to_numpy()
        out[key]=m['average']+value
    out['blend']=out[['relative','robust','shallow']].mean(axis=1)
    out['downside']=m['quantile'].predict(frame[m['riskcols']])*frame.risk
    out['rule']=out.average-1.2816*frame.vol20*np.sqrt(H)
    return out

def walk(tab,folder):
    folds=[]
    for year in range(2015,2025):
        val=tab[tab.date.str[:4]==str(year)]
        fitrows=t.training_rows(tab,val.date.min())
        assert fitrows.exit_date.max()<val.date.min()
        folds.append(predict(fit(fitrows),val))
        note(folder,'annual-fit',year=year,n=len(fitrows),last=fitrows.exit_date.max(),first=val.date.min(),models=MODELS+['quantile'])
    return pd.concat(folds,ignore_index=True)

def rank(frame,k):
    return t.daily_rank_quality(frame,k).fillna(0)

def stats(table,k):
    series=rank(table,k)
    return dict(rank=float(series.mean()),interval=t.block_range(series),
                rank_years=series.groupby(series.index.str[:4]).mean().to_dict(),
                mse_gain=float(1-((table[k]-table.target)**2).sum()/((table.average-table.target)**2).sum()),
                direction=float(((table[k]>0)==(table.target>0)).mean()))

def allocate(a,control=False):
    if control:
        return np.full(len(NAMES),.90/len(NAMES))
    w=np.zeros(len(NAMES))
    by_sector={}
    for j in np.argsort(-a,kind='stable'):
        if a[j]<=COST: break
        sector=t.SECTOR[NAMES[j]]
        w[j]=max(0.,min(.10,.25-by_sector.get(sector,0),.90-w.sum()))
        by_sector[sector]=by_sector.get(sector,0)+w[j]
    return w

def simulate(scored,key,op,cl,fee=COST,delay=0):
    # Every five sessions rebalance to fixed weights using only the decision-day score.
    dates=pd.Index(sorted(scored.date.unique()))
    pos=op.index.get_indexer(dates)+1+delay
    assert (np.diff(pos)==1).all()
    pos=pos[pos+H<len(op)]
    raw=op[NAMES].to_numpy()
    close=cl[NAMES].to_numpy()
    if key=='equal':
        w=np.tile(allocate(None,True),(len(pos),1))
    else:
        arr=scored.pivot(index='date',columns='symbol',values=key).loc[dates,NAMES].to_numpy()[:len(pos)]
        w=np.array([allocate(a) for a in arr])
    # Include each daily close and next open. Charge half cost on entry and half on exit.
    ids=pos[:,None]+np.arange(H)
    marks=np.stack([close[ids],raw[ids+1]],axis=2).reshape(len(pos),2*H,-1)
    change=np.einsum('ijk,ik->ij',marks/raw[pos,None,:]-1,w)
    change-=w.sum(axis=1)[:,None]*fee/2
    change[:,-1]-=w.sum(axis=1)*fee/2
    profits,dds=[],[]
    for off in range(H):
        p=change[off::H]+1
        path=(np.cumprod(np.r_[1,p[:-1,-1]])[:,None]*p).ravel()
        path=np.r_[1.,path]
        profits.append(float((path[-1]-1)*900))
        dds.append(float((1-path/np.maximum.accumulate(path)).max()))
    return dict(median_profit=float(np.median(profits)),profits=profits,worst_drawdown=max(dds),drawdowns=dds,
                invested=float(w.sum(axis=1).mean()))

def run_study():
    if os.name=='nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
    run=ROOT/'runs'/datetime.now().strftime('prices-study-%Y%m%d-%H%M%S')
    run.mkdir()
    start=time.time()
    try:
        note(run,'plan',candidates=MODELS,development='2015-2020, exits before 2021',confirmation='2021-2024',
             selection='Highest development rank beating ridge in at least four of six years, else ridge. Compare in later folds without retuning.',
             benchmark='Better than ridge in 7/10 years, positive rank interval, positive net profit, <30% worst decline. Compare equal weight and SPY.')
        prices,digest=load()
        tab,op,cl=make_table(prices)
        scored=walk(tab,run)
        # Restore the exact prior ridge and downside as unchanged comparisons for the whole period.
        old=pd.read_parquet(BASE/'forecasts.parquet',filters=[('date','<',t.HOLDOUT)])
        assert old.exit_date.max()<t.HOLDOUT
        assert old[['date','symbol']].equals(scored[['date','symbol']])
        np.testing.assert_allclose(old.target,scored.target)
        scored['ridge']=old.ridge
        scored['prior_q']=old.downside
        scored['average']=old.average
        dev=scored[scored.exit_date<'2021-01-01']
        devrank={k:rank(dev,k) for k in MODELS}
        annual=pd.DataFrame(devrank).groupby(lambda d:d[:4]).mean()
        eligible=[k for k in MODELS if k=='ridge' or (annual[k]>annual.ridge).sum()>=4]
        chosen=max(eligible,key=lambda k:devrank[k].mean())
        note(run,'lock',chosen=chosen,eligible=eligible,development_rank={k:float(v.mean()) for k,v in devrank.items()})
        report=dict(chosen=chosen,prices_sha256=digest,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        for name,part in [('development',dev),('later',scored[scored.date>='2021-01-01']),('all',scored)]:
            report[name]={}
            for k in MODELS+['equal','ret60']:
                s=stats(part,k) if k in MODELS else {}
                s['account']=simulate(part,k,op,cl)
                if k in (chosen,'ridge','equal'):
                    s['double_cost']=simulate(part,k,op,cl,fee=2*COST)
                    s['late']=simulate(part,k,op,cl,delay=1)
                report[name][k]=s
                note(run,name+'-'+k,rank=s.get('rank'),net=s['account']['median_profit'],drawdown=s['account']['worst_drawdown'])
            report[name]['spy']=t.hold_benchmark(op,part)
            report[name]['downside']={}
            for k in ['prior_q','rule','downside']:
                err=part.target-part[k]
                report[name]['downside'][k]=dict(below=float((err<0).mean()),loss=float(np.maximum(.1*err,-.9*err).mean()))
            if chosen!='ridge':
                report[name]['rank_difference_interval']=t.block_range(rank(part,chosen)-rank(part,'ridge'))
        scored.to_parquet(run/'forecasts.parquet')
        final=fit(tab)
        # Original ridge fit also used the early dates before longer lookbacks were available.
        oldtab,_=t.build_table(prices)
        final['ridge']=t.RETURN_MODELS['ridge']().fit(oldtab[t.FEATURES],oldtab.target)
        final['chosen']=chosen
        joblib.dump(final,run/'models.joblib')
        check=tab.tail(42)
        names=MODELS+['downside']
        saved=predict(final,check)
        saved.to_parquet(run/'sample.parquet')
        np.testing.assert_allclose(saved[names],predict(joblib.load(run/'models.joblib'),check)[names],rtol=0,atol=1e-10)
        report.update(n=len(tab),last=tab.exit_date.max(),elapsed=time.time()-start)
        save(run/'report.json',report)
        note(run,'complete',details=report,verified=42)
    except BaseException as e:
        note(run,'failed',error=repr(e))
        raise

if __name__=='__main__':
    run_study()
