"""Learn guidance direction from words and local grammatical cues. Provisional, no prices."""
from train_guidance import RUNS,ROOT,sha,save,record,low_priority,datetime,np,json,joblib,re
from train_guidance import LABELS,Counter,classification_report,confusion_matrix,f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline,FeatureUnion
from sklearn.preprocessing import Normalizer
from sklearn.base import BaseEstimator,TransformerMixin

INITIAL=RUNS/'guidance-20261222-220040'
KEY=r'\b(?:guidance|outlook|forecast(?:s|ing)?|projection(?:s)?|expectations?|expect(?:s|ed)?|target(?:s)?)\b'
VAR={
    'lift':r'rais\w+|lift(?:ing|ed|s)?|boost\w*|increas\w+|upward\w*|upgrad\w+|hike\w*',
    'hold':r'(?:re)?affirm\w*|confirm\w*|reiterat\w*|maintain\w*|unchanged|no change|continu\w* to (?:expect|forecast)|stand by|still expect|on track|support\w*',
    'lower':r'cut(?:s|ting)?|lower(?:s|ing|ed)?|reduc\w*|decreas\w+|slash\w*|downward\w*|trim\w*|downgrad\w*',
    'stop':r'withdr(?:aw\w*|ew)|suspend\w*|suspension|pull(?:s|ed|ing)?|rescind\w*|retract\w*|cancel\w*|no longer (?:valid|stand by)',
    'change':r'revis\w*|updat\w*|narrow\w*|provid\w*|issu\w*|announc\w*|now expect\w*'}
FIN=r'\b(?:sales|revenue\w*|growth|profit\w*|eps|earnings|income|margin\w*|tax rate|cash flow|financial|ebitda|expenditures?|expenses?|affo|diluted)\b'
PERIOD=r'\b(?:full.year|fiscal|q[1-4]|fy|quarter\w*|20\d\d|annual|year.end|next year)\b'

def cues(text):
    s=' '.join(text.lower().split())
    keys=list(re.finditer(KEY,s))
    flags={}
    for label,pat in [('focus',KEY),('financial',FIN),('period',PERIOD),('level',r'\$\s*\d+|\d+\s*%|\brange\b'),
                      ('disclaimer',r'forward.looking|believes?|risks?|government|conference call|webcast|leadership'),
                      ('prior',r'\bprevious(?:ly)?\b|\bprior\b'),('comparison',r'year.over.year|prior year|vs\.? last year'),
                      ('past',r'\bwas\b|exceed\w*|above|shortfall|beat\b|results? (?:were|of)'),
                      ('prospective',r'will (?:update|provide|discuss)|not (?:providing|issuing)'),
                      ('numerical',r'\$\s*[\d.]+ (?:to|-) \$?\s*[\d.]+')]:
        if re.search(pat,s): flags[label]=1.
    for name,pat in VAR.items():
        for m in re.finditer(r'\b(?:'+pat+r')\b',s):
            if re.search(r'\b(?:not|never|no)\s+(?:be\s+)?$',s[:m.start()]) and name!='stop':
                flags['negated']=1.
                continue
            for k in keys:
                if m.end()<=k.start(): gap=s[m.end():k.start()]
                elif m.start()>=k.end(): gap=s[k.end():m.start()]
                else: gap=''
                if len(gap)>90 or re.search(r'[;!?•]|\.\s+[a-z]',gap): continue
                if name in ['lift','lower'] and re.search(r'\d+%|(?:versus|year.over.year|compared with|prior year)|\$\d',gap): continue
                flags[name+'_near']=3.
                if len(gap)<46: flags[name+'_close']=2.
                if len(gap)<22: flags[name+'_adjacent']=1.
                if name in ['lift','lower','stop','hold'] and re.search(r'(?:previously|earlier|during the first quarter|last quarter)\s+(?:the company\s+)?$',s[:m.start()]): flags['historical']=2.
    if not flags: flags['other']=1.
    return flags

class CueFeatures(BaseEstimator,TransformerMixin):
    def fit(self,x,y=None):
        return self
    def transform(self,x):
        return [cues(s) for s in x]

def score(run,key,model,parts):
    report={}
    for name,rows in parts.items():
        text=[r['text'] for r in rows]
        truth=[r['label'] for r in rows]
        pred=model.predict(text)
        result=classification_report(truth,pred,labels=LABELS,zero_division=0,output_dict=True)
        result.update(correct=sum(p==y for p,y in zip(pred,truth)),n=len(rows),
                      matrix=confusion_matrix(truth,pred,labels=LABELS).tolist(),
                      observed_f1=float(f1_score(truth,pred,labels=sorted(set(truth)),zero_division=0,average='macro')),
                      predictions={r['id']:str(p) for r,p in zip(rows,pred)})
        report[name]=result
    save(run/(key+'.json'),report)
    summary={k:[r['correct'],r['n'],r['observed_f1']] for k,r in report.items()}
    record(run,key,scores=summary)
    return summary

def main():
    low_priority()
    run=RUNS/datetime.now().strftime('guidance-plus-%Y%m%d-%H%M%S')
    run.mkdir()
    trial='setup'
    try:
        parts=json.loads((INITIAL/'passages.json').read_text())
        rare=json.loads((INITIAL/'rare-sec.json').read_text())
        assert all(r['year']<=2020 if r['split']=='train' else r['year']==2022 for r in rare)
        train=parts['train']+[r for r in rare if r['split']=='train']
        validation=parts['validation']+parts['new_companies']
        check=[r for r in rare if r['split']=='rare_check']
        assert len(set(r['id'].replace('-','') for r in train+validation+check))==len(train+validation+check)
        assert len(set(r['text'] for r in train+validation+check))==len(train+validation+check)
        cfg=dict(source=INITIAL.name,code=sha(ROOT/'guidance_cues.py'),rare=sha(INITIAL/'rare-sec.json'),
                 labels=LABELS,training=dict(Counter(r['label'] for r in train)),validation=dict(Counter(r['label'] for r in validation)),
                 rare_check=dict(Counter(r['label'] for r in check)),decision='Compare fixed methods on provisional labels. Rare check is deliberately enriched and kept separate. No deployment.')
        save(run/'config.json',cfg)
        record(run,'plan',**cfg)
        save(run/'sources.json',rare)
        out={}
        for trial in ['words','cues','cues_augmented']:
            rows=train+parts['synthetic'] if trial=='cues_augmented' else train
            text=[r['text'] for r in rows]
            truth=[r['label'] for r in rows]
            features=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
            if trial!='words':
                features=FeatureUnion([('text',features),('grammar',make_pipeline(CueFeatures(),DictVectorizer()))])
            model=make_pipeline(features,LogisticRegression(alpha=.4,class_weight='balanced',max_iter=2000))
            model.fit(text,truth)
            path=run/(trial+'.joblib')
            joblib.dump(model,path)
            sample=[r['text'] for r in validation+check]
            np.testing.assert_array_equal(model.predict(sample),joblib.load(path).predict(sample))
            out[trial]=score(run,trial,model,dict(validation=validation,new_companies=parts['new_companies'],
                rare_check=check,probe=parts['probe']))
        save(run/'scores.json',out)
        record(run,'complete',results=out)
    except BaseException as err:
        record(run,trial,failed=repr(err))
        raise
