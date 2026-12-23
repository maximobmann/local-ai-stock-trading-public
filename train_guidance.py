"""Provisional guidance recognition on fixed price-blind SEC passages. Do not use for decisions."""
from guidance_data import annotate,DATA,RUNS,ROOT,save
from train_filings import record,SEEDS,BATCH,MODEL,REVISION
from continue_filings import low_priority,sha
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np
from collections import Counter
from datetime import datetime
import json, joblib, re, time

LABELS=['raised','maintained','cut','withdrawn','absent','unclear']
LENGTH=112

def synthetic():
    frames=[
        'The company {} its full year {} guidance.',
        'Our management team {} its {} outlook for the coming quarter.',
        'At the earnings call, the issuer {} its previous forecast for {}.',
        'Today the board {} the annual {} projection in response to recent developments.',
        'Following the update, management {} its expectations for {} this year.',
        'The group {} the {} guidance it issued in March.'
    ]
    metrics=['EPS','sales growth','operating income','adjusted profit','revenue','free cash flow']
    verbs={'raised':['raised','increased','lifted','revised upward','boosted','upgraded'],
           'maintained':['reaffirmed','reiterated','maintained','confirmed','left unchanged','restated'],
           'cut':['lowered','cut','reduced','revised downward','trimmed','decreased'],
           'withdrawn':['withdrew','suspended','retracted','rescinded','pulled','cancelled'],
           'absent':['discussed past performance against','reported results above','reported results below','outperformed','fell short of','exceeded'],
           'unclear':['provided','updated','announced','published','issued','narrowed']}
    rows=[]
    for label,choices in verbs.items():
        for j,verb in enumerate(choices):
            for i,frame in enumerate(frames):
                text=frame.format(verb,metrics[(2*j+i)%6])
                rows.append(dict(id=f'synthetic-{label}-{i}-{j}',label=label,text=text,source='synthetic'))
    return rows

def challenges():
    groups=[
        ['We now project higher full-year profit than we did last month.','We are raising earnings guidance as demand rebounds.','Revenue guidance moves up from 10 to 12 billion.','Management lifts its annual outlook for sales.','The revenue projection was increased again.'],
        ['The full-year target remains unchanged.','We stand by our prior cash flow forecast.','The company is maintaining guidance despite weaker orders.','We did not lower our outlook. It is unchanged.','We still expect revenue of $10 billion, exactly as in April.'],
        ['Management slashed its annual earnings estimate.','We are cutting our revenue outlook for this year.','We now see earnings of $2 per share versus our previous $3 forecast.','The new outlook for revenue is below our prior estimate.','The company lowers its operating margin guidance.'],
        ['The firm will no longer stand by the projections issued in June.','Prior earnings guidance is withdrawn effective immediately.','We are suspending all previously announced forecasts for this fiscal year.','Our prior outlook is no longer valid and will not be replaced.','The company has pulled its earlier revenue targets.'],
        ['Sales rose 12 percent last quarter.','Management offered no earnings forecast for next year.','Last quarter the firm withdrew guidance. Today it reported actual sales.','Shares rose after quarterly profit beat analyst expectations.','This guidance describes accounting policy.'],
        ['The new annual profit range is four to five billion.','Revenue may drop next year, according to our initial forecast.','Management updated its financial outlook without providing details.','The company now projects sales growth of 7 percent.','Management narrowed both ends of its previous range.']
    ]
    return [dict(id=f'probe-{i}-{j}',text=text,label=LABELS[i],source='synthetic diagnostic') for i,g in enumerate(groups) for j,text in enumerate(g)]

def dataset():
    rows=annotate()
    seen=[]
    groups={k:[] for k in ['train','validation','new_companies']}
    rejected=[]
    for r in rows:
        words=re.findall(r'[a-z]+',r['text'].lower())
        fp=set(zip(words,words[1:],words[2:]))
        if not fp or any(len(fp & other)>=.82*max(len(fp),len(other)) for other in seen):
            rejected.append(r['id'])
            continue
        seen.append(fp)
        groups[r['split']].append(r)
    groups['synthetic']=synthetic()
    groups['probe']=challenges()
    return groups,rejected

def evaluate(run,name,pred,parts):
    report={}
    start=0
    for group in ('validation','new_companies','probe','combined'):
        block=parts[group] if group!='combined' else parts['validation']+parts['new_companies']
        if group=='combined':
            start=0
        y=[r['label'] for r in block]
        p=pred[start:start+len(y)]
        start+=len(y)
        assert len(p)==len(y)
        s=classification_report(y,p,labels=LABELS,zero_division=0,output_dict=True)
        s['matrix']=confusion_matrix(y,p,labels=LABELS).tolist()
        s['predictions']={r['id']:str(a) for r,a in zip(block,p)}
        s['correct']=sum(a==b for a,b in zip(y,p))
        s['represented_f1']=float(f1_score(y,p,labels=sorted(set(y)),zero_division=0,average='macro'))
        report[group]=s
    save(run/(name+'.json'),report)
    scores={k:[v['correct'],len(v['predictions']),v['represented_f1']] for k,v in report.items()}
    record(run,name,scores=scores)
    return scores

def main():
    low_priority()
    run=RUNS/datetime.now().strftime('guidance-%Y%m%d-%H%M%S')
    run.mkdir()
    trial='setup'
    start=time.time()
    try:
        parts,rejected=dataset()
        save(run/'passages.json',parts)
        cfg=dict(sources=sha(DATA),code=sha(ROOT/'train_guidance.py'),labels_code=sha(ROOT/'guidance_data.py'),
                 counts={k:dict(Counter(r['label'] for r in v)) for k,v in parts.items()},
                 rejected=rejected,model=MODEL,revision=REVISION,seeds=SEEDS,tokens=LENGTH,
                 batch=BATCH,epochs=4,lr=[2e-5,3e-4],labels=LABELS,device='cpu',precision='bf16',
                 goal='Practice only. Compare macro F1 for observed classes and inspect rare-case probes separately. No promotion without human review and real evidence for cuts and withdrawals.')
        save(run/'config.json',cfg)
        record(run,'start',**cfg)
        train=parts['train']+parts['synthetic']
        test=parts['validation']+parts['new_companies']+parts['probe']
        texts=[r['text'] for r in train+test]
        y=[r['label'] for r in train]
        scores={}
        scores['constant']=evaluate(run,'constant',['absent']*len(test),parts)
        for name in ['real_words','words','char_words','frozen']:
            trial=name
            n=len(parts['train']) if name=='real_words' else len(train)
            inputs=texts
            pre=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
            if name=='char_words':
                pre=FeatureUnion([('words',pre),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])
            if name=='frozen':
                features,mask,inputs,tokens=encode(run,texts)
                pre=StandardScaler()
            clf=make_pipeline(pre,LogisticRegression(alpha=100 if name=='frozen' else .25,class_weight='balanced',max_iter=2000))
            clf.fit(inputs[:n],y[:n])
            path=run/(name+'.joblib')
            joblib.dump(clf,path)
            pred=clf.predict(inputs[len(train):])
            np.testing.assert_array_equal(pred,joblib.load(path).predict(inputs[len(train):]))
            scores[name]=evaluate(run,name,pred,parts)
        for seed in SEEDS:
            trial=f'tuned-{seed}'
            scores[trial]=tune(run,seed,features,mask,tokens,y,parts)
        save(run/'scores.json',scores)
        record(run,'complete',seconds=round(time.time()-start,2))
    except BaseException as e:
        record(run,trial,failed=repr(e))
        raise

def encode(run, texts):
    import torch
    from transformers import AutoModel, AutoTokenizer, logging

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    logging.disable_progress_bar()
    logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.save_pretrained(run / "tokenizer")
    tokens = tokenizer(texts, max_length=LENGTH, truncation=True, padding="max_length", return_tensors="pt")
    base = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval()
    features, pooled = [], []
    mask = tokens["attention_mask"]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(texts), BATCH):
            m = mask[i:i+BATCH]
            out = base(input_ids=tokens["input_ids"][i:i+BATCH], attention_mask=m, output_hidden_states=True)
            features.append(out.hidden_states[-2].clone())
            pooled.append((out.last_hidden_state * m[..., None]).sum(1) / m.sum(1, True))
            if i % 128 == 0:
                print(datetime.now().strftime("%H:%M:%S"), "Encoded", i+len(m), "/", len(texts), flush=True)
    return torch.cat(features), mask, torch.cat(pooled).float().numpy(), tokens


def tune(run, seed, features, mask, tokens, y, parts):
    """Cache the first five layers once. Save ordinary, portable DistilBERT weights."""
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, attention_dropout=0., num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)})
    model.distilbert.requires_grad_(False)
    block = model.distilbert.transformer.layer[-1].requires_grad_(True)
    head = torch.nn.Sequential(model.pre_classifier, torch.nn.ReLU(), model.dropout, model.classifier)
    optimizer = torch.optim.AdamW([dict(params=block.parameters(), lr=2e-5),
                                   dict(params=head.parameters(), lr=3e-4)], weight_decay=.01)
    truth = torch.tensor([LABELS.index(n) for n in y])
    weight = len(y) / (len(LABELS) * truth.bincount().float())
    valid = torch.arange(len(y), len(features))

    def predict(ix):
        m = mask[ix, None, None, :].bool()
        return head(block(features[ix], attention_mask=m)[:, 0])

    def check_cache(loaded):
        ix = valid[:8]
        direct = loaded(input_ids=tokens["input_ids"][ix], attention_mask=mask[ix]).logits
        torch.testing.assert_close(predict(ix), direct, atol=1e-5, rtol=1e-4)

    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        check_cache(model)
    for epoch in (1, 2, 3, 4):
        block.train()
        head.train()
        losses = []
        for step, ix in enumerate(torch.randperm(len(y)).split(BATCH)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = predict(ix)
            loss = torch.nn.functional.cross_entropy(logits.float(), truth[ix], weight)
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            if step % 10 == 0:
                print(datetime.now().strftime("%H:%M:%S"), "seed", seed, "epoch", epoch, "step", step+1,
                      "mean loss", round(np.mean(losses), 4), flush=True)
        record(run, f"tuned-{seed}-epoch-{epoch}", loss=float(np.mean(losses)))
    model.eval()
    folder = run / f"tuned-{seed}"
    model.save_pretrained(folder)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        check_cache(AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval())
        pred = torch.cat([predict(ix) for ix in valid.split(BATCH)]).argmax(1)
    return evaluate(run, folder.name, np.array(LABELS)[pred.numpy()], parts)


if __name__ == "__main__":
    main()


