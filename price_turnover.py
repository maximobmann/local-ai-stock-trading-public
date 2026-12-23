"""Additional diagnostic. Learn on older out-of-fold predictions only, then charge actual changes in holdings."""
from price_risk import *
from price_study import allocate
SOURCE=ROOT/'runs'/'prices-risk-20261222-220200'
FEATURES=['ridge','slow','fast','shrunk']

def stacked(scored):
    x=scored[FEATURES]-scored.groupby('date')[FEATURES].transform('mean')
    target=scored.target-scored.groupby('date').target.transform('mean')
    pred=scored.ridge.copy()
    audit=[]
    for year in range(2017,2025):
        val=scored.date.str[:4]==str(year)
        train=scored.exit_date<scored.loc[val,'date'].min()
        model=Ridge(alpha=.2,fit_intercept=False).fit(x[train],target[train].clip(-.10,.10))
        pred.loc[val]=model.predict(x[val])+scored.loc[val].groupby('date').ridge.transform('mean')
        audit.append(dict(year=year,last_train=scored.loc[train,'exit_date'].max(),first_val=scored.loc[val,'date'].min(),
                          coefficients=model.coef_.tolist()))
    return pred,audit,Ridge(alpha=.2,fit_intercept=False).fit(x,target.clip(-.10,.10))

def account(frame,op,cl,key,h,fee=.002,delay=0):
    cl_values=cl[NAMES].to_numpy()
    days=sorted(frame.date.unique())
    start=op.index.get_indexer(days)+1+delay
    start=start[start+h<len(op)]
    assert (np.diff(start)==1).all()
    n=len(start)
    arr=lambda k:frame.pivot(index='date',columns='symbol',values=k).loc[days,NAMES].to_numpy()[:n]
    if key=='equal':
        w=np.full((n,len(NAMES)),.90/len(NAMES))
    else:
        w=np.stack([allocate(a) for a in arr(key)])
    w*=np.minimum(1.,.10/(arr('market_vol')*np.sqrt(252)))
    w*=np.minimum(1.,.25/(arr('risk')*np.sqrt(252/h)))
    opens=op[NAMES].to_numpy()
    idx=start[:,None]+np.arange(h)
    marks=np.stack([cl[NAMES].to_numpy()[idx],opens[idx+1]],axis=2).reshape(n,2*h,-1)
    paths=[]
    for off in range(h):
        cash=peak=900.
        units=np.zeros(len(NAMES))
        worst=traded=cost=0.
        stop=False
        for i in range(off,n,h):
            prices=opens[start[i]]
            old=prices*units
            equity=cash+old.sum()
            # Size using the last close, never the next execution price.
            prior=cash+cl_values[start[i]-1]@units
            dd=1-prior/peak
            target=w[i]*(.5 if dd>=.10 else 1.)*prior
            # Use dollar orders capped at current cash and exposure ceilings at fill.
            target=np.minimum(target, .10*equity)
            target*=min(1.,.90*equity/max(target.sum(),.01),equity/max(prior,.01))
            turnover=np.abs(target-old).sum()
            charge=fee*.5*turnover
            cash=equity-target.sum()-charge
            units=target/prices
            traded+=turnover
            cost+=charge
            assert cash>=-1e-6
            values=marks[i]@units+cash
            peaks=np.maximum.accumulate(np.r_[peak,equity,equity-charge,values])
            pathslice=np.r_[equity,equity-charge,values]
            worst=max(worst,float((1-pathslice[:-1]/peaks[1:-1]).max()))
            peak=peaks[-2]
            if worst>=.20:
                stop=True
                break
        final=units@marks[i,-1]
        peak=max(peak,cash+final)
        cost+=final*fee/2
        end=cash+final*(1-fee/2)
        worst=max(worst,1-end/peak)
        paths.append(dict(profit=float(end-900),fees=float(cost),drawdown=float(worst),paused=stop))
    return dict(net=float(np.median([r['profit'] for r in paths])),
                worst=max(r['drawdown'] for r in paths),paused=sum(r['paused'] for r in paths),paths=paths)

def main():
    if os.name=='nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
    run=ROOT/'runs'/datetime.now().strftime('prices-turnover-%Y%m%d-%H%M%S')
    run.mkdir()
    try:
        note(run,'plan',parent=SOURCE.name,features=FEATURES,alpha=.2,horizons=[5,10],
             purpose='Exploratory. No retuning after prior study. 2015-16 ridge warmup, then a rolling combination. Costs on changed dollar positions plus final sale. Volatility and drawdown limits as before.')
        p,digest=load()
        _,op,cl=make_table(p,h=5)
        results={}
        for h in (5,10):
            frame=pd.read_parquet(SOURCE/f'forecasts-{h}.parquet',filters=[('date','<',t.HOLDOUT)])
            assert frame.exit_date.max()<t.HOLDOUT
            frame['stack'],audit,model=stacked(frame)
            joblib.dump(model,run/f'weights-{h}.joblib')
            loaded=joblib.load(run/f'weights-{h}.joblib')
            x=frame[FEATURES]-frame.groupby('date')[FEATURES].transform('mean')
            np.testing.assert_array_equal(loaded.predict(x),model.predict(x))
            frame.to_parquet(run/f'forecasts-{h}.parquet')
            result={'training':audit,'scores':{}}
            for key in ('stack','ridge','slow','equal'):
                item={}
                if key!='equal':
                    item['stats']=stats(frame,key)
                    item['after_warmup']=stats(frame[frame.date>='2017'],key)
                for name,fee,delay in [('ordinary',.002,0),('double',.004,0),('late',.002,1)]:
                    item[name]=account(frame,op,cl,key,h,fee,delay)
                item['later']=account(frame[frame.date>='2021'],op,cl,key,h)
                result['scores'][key]=item
                note(run,f'{h}-{key}',net=item['ordinary']['net'],worst=item['ordinary']['worst'],
                     double=item['double']['net'],late=item['late']['net'],rank=item.get('stats',{}).get('rank'))
            results[str(h)]=result
        save(run/'results.json',results)
        note(run,'complete',prices=digest,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scores=results)
    except BaseException as e:
        note(run,'failed',error=repr(e))
        raise
if __name__=='__main__':
    main()
