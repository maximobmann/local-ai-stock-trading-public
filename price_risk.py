"""Test simpler predeclared return models and a separate volatility sizing control."""
from price_study import ROOT,load,save,note,stats,make_table,t,simulate,NAMES,COST
from datetime import datetime
from pathlib import Path
import json,time,os,ctypes,hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

RAW=['ret1','ret5','ret20','ret60','rel1','rel5','rel20','rel60','vol20','vol60','gap']
SLOW=['rel1','rel5','rel20','rel60','gap','ret1','ret5','momentum','risk','beta','draw','turnover','single']
FAST=['ret1','rel1','x2','x5','overnight5','intraday5','turnover','residual','volchange','risk']
CANDIDATES={'ridge':(t.FEATURES,100),'shrunk':(RAW,80000),'slow':(SLOW,40000),'fast':(FAST,40000)}
ALL=list(CANDIDATES)+['pooled']

def fit(f):
    trained={}
    for key,(features,strength) in CANDIDATES.items():
        y=f.target if key=='ridge' else f.target.clip(f.target.quantile(.01),f.target.quantile(.99))
        trained[key]=make_pipeline(StandardScaler(),Ridge(alpha=strength)).fit(f[features],y)
    return trained

def predict(models,rows):
    out=rows[['symbol','date','exit_date','target','ret60','risk','market_vol']].copy()
    for key,(features,_) in CANDIDATES.items():
        out[key]=models[key].predict(rows[features])
    out['pooled']=out[['shrunk','slow','fast']].mean(axis=1)
    return out

def replay(scored,key,op,cl,fee=COST,delay=0,scaled=True):
    # 10% annual volatility budget scaled by trailing market and security volatility.
    # Size at previous close. If a 20% pause is triggered, keep cash through the end.
    # This deliberately does not model restarting, execution failures or intraday adverse moves.
    dates=sorted(scored.date.unique())
    idx=op.index.get_indexer(dates)+1+delay
    n=(idx+5<len(op)).sum()
    ix=idx[:n]
    assert np.all(np.diff(ix)==1)
    arr=lambda k: scored.pivot(index='date',columns='symbol',values=k).loc[dates,NAMES].to_numpy()[:n]
    volatility=arr('risk')*np.sqrt(252/5)
    market=arr('market_vol')*np.sqrt(252)
    if key=='equal':
        weights=np.full((n,len(NAMES)),.9/len(NAMES))
    else:
        from price_study import allocate
        weights=np.array([allocate(x) for x in arr(key)])
    if scaled:
        weights*=np.minimum(1.,.10/np.maximum(.01,market))
        weights*=np.minimum(1.,.25/np.maximum(.01,volatility))
    opens=op[NAMES].to_numpy()
    ids=ix[:,None]+np.arange(5)
    marks=np.stack([cl[NAMES].to_numpy()[ids],opens[ids+1]],axis=2).reshape(n,10,-1)
    delta=np.einsum('ijk,ik->ij',marks/opens[ix,None,:]-1,weights)
    delta-=weights.sum(axis=1)[:,None]*fee/2
    delta[:,-1]-=weights.sum(axis=1)*fee/2
    allpaths=[]
    for offset in range(5):
        cash=peak=900.
        worst=0.
        invested=[]
        stopped=False
        for i in range(offset,n,5):
            draw=1-cash/peak
            size=0. if stopped else (.5 if scaled and draw>=.1 else 1.)
            invested.append(size*weights[i].sum())
            if not size:
                continue
            values=cash*(1+delta[i]*size)
            peaks=np.maximum.accumulate(np.r_[peak,values])[1:]
            decline=(1-values/peaks).max()
            worst=max(worst,float(decline))
            stopped=bool(scaled and worst>=.20)
            cash=float(values[-1])
            peak=peaks[-1]
        allpaths.append(dict(profit=cash-900,drawdown=worst,invested=float(np.mean(invested)),paused=stopped))
    return dict(profit=float(np.median([p['profit'] for p in allpaths])),
                worst=max(p['drawdown'] for p in allpaths),paused=sum(p['paused'] for p in allpaths),
                exposure=float(np.mean([p['invested'] for p in allpaths])),paths=allpaths)

def study():
    if os.name=='nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
    run=ROOT/'runs'/datetime.now().strftime('prices-risk-%Y%m%d-%H%M%S')
    run.mkdir()
    start=time.time()
    try:
        prices,digest=load()
        meta=dict(candidates=CANDIDATES,models=ALL,horizons=[5,1,10],seed=7,cost=COST,digest=digest,
            selection='5 days only. 2015-2020 exits. Require positive profit, <30% loss, better rank than original in 4 of 6 years. Compare to volatility-sized ridge and equal weights. Freeze before 2021-24. Secondary horizons are diagnostic only.',
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),library=hashlib.sha256((ROOT/'price_study.py').read_bytes()).hexdigest())
        note(run,'plan',**meta)
        result={}
        for h in [5,1,10]:
            table,op,cl=make_table(prices,h)
            table['single']=table.symbol.isin([n for n in NAMES if t.SECTOR[n]!=n]).astype(float)
            folds=[]
            for year in range(2015,2025):
                val=table[table.date.str[:4]==str(year)]
                earlier=table[table.exit_date<val.date.min()]
                assert earlier.exit_date.max()<val.date.min()
                pred=predict(fit(earlier),val)
                pred['average']=earlier.target.mean()
                folds.append(pred)
            scored=pd.concat(folds,ignore_index=True)
            if h==5:
                prior=pd.read_parquet(ROOT/'runs/20261221-221811/forecasts.parquet',filters=[('date','<',t.HOLDOUT)])
                assert prior[['date','symbol']].equals(scored[['date','symbol']]) and prior.exit_date.max()<t.HOLDOUT
                np.testing.assert_allclose(prior.target,scored.target)
                scored['ridge']=prior.ridge
                scored['average']=prior.average
            scored.to_parquet(run/f'forecasts-{h}.parquet')
            results={}
            for group,frame in [('development',scored[scored.exit_date<'2021-01-01']),('later',scored[scored.date>='2021-01-01']),('all',scored)]:
                groupres={}
                for key in ALL+(['equal','ret60'] if h==5 else []):
                    s=stats(frame,key) if key in ALL else {}
                    if h==5:
                        s['scaled']=replay(frame,key,op,cl)
                        s['standard']=replay(frame,key,op,cl,scaled=False)
                    if key in ALL:
                        s['wins']=sum(v>groupres['ridge']['rank_years'][y] for y,v in s['rank_years'].items()) if key!='ridge' else 0
                    groupres[key]=s
                if h==5 and group=='development':
                    eligible=[k for k in ALL if (k=='ridge' or (groupres[k]['wins']>=4 and groupres[k]['rank']>groupres['ridge']['rank'])) and groupres[k]['scaled']['worst']<.30 and groupres[k]['scaled']['profit']>0]
                    locked=max(eligible,key=lambda k:groupres[k]['scaled']['profit']) if eligible else 'ridge'
                    meta.update(eligible=eligible,locked=locked)
                    note(run,'locked',eligible=eligible,locked=locked)
                if h==5:
                    for k in sorted({locked,'ridge','equal'}):
                        groupres[k]['late']=replay(frame,k,op,cl,delay=1)
                        groupres[k]['double']=replay(frame,k,op,cl,fee=.004)
                    groupres['spy']=t.hold_benchmark(op,frame)
                results[group]=groupres
                note(run,f'{h}-{group}',ranks={k:round(groupres[k]['rank'],4) for k in ALL})
            models=fit(table)
            if h==5:
                tab,_=t.build_table(prices)
                models['ridge']=t.RETURN_MODELS['ridge']().fit(tab[t.FEATURES],tab.target)
            path=run/f'models-{h}.joblib'
            joblib.dump(models,path)
            sample=table.tail(42)
            sample.to_parquet(run/f'inputs-{h}.parquet')
            expected=predict(models,sample)
            expected.to_parquet(run/f'check-{h}.parquet')
            np.testing.assert_allclose(expected[ALL],predict(joblib.load(path),sample)[ALL],rtol=0,atol=1e-10)
            result[str(h)]=results
            save(run/'results.json',result)
        save(run/'settings.json',meta)
        note(run,'complete',seconds=round(time.time()-start,2),chosen=locked,report=result)
    except BaseException as e:
        note(run,'failed',error=repr(e))
        raise

if __name__=='__main__':
    study()
