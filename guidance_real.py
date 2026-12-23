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


from guidance_cues import INITIAL, score
class Reader:
    def __init__(self,run,seed):
        import torch
        from transformers import AutoModelForSequenceClassification,AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(run/'tokenizer',local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(run/f'tuned-{seed}',local_files_only=True).eval()
    def predict(self,texts):
        import torch
        x=self.tokenizer(texts,max_length=LENGTH,truncation=True,padding="max_length",return_tensors="pt")
        with torch.inference_mode(),torch.autocast("cpu",torch.bfloat16):
            result=torch.cat([self.model(input_ids=x.input_ids[i:i+BATCH],attention_mask=x.attention_mask[i:i+BATCH]).logits
                              for i in range(0,len(texts),BATCH)]).argmax(1).tolist()
        return np.array([LABELS[i] for i in result])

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
    run=RUNS/datetime.now().strftime('guidance-real-%Y%m%d-%H%M%S')
    run.mkdir()
    trial='setup'
    try:
        parts=json.loads((INITIAL/'passages.json').read_text())
        rare=json.loads((INITIAL/'rare-sec.json').read_text())
        train=parts['train']+[r for r in rare if r['split']=='train']
        check=[r for r in rare if r['split']=='rare_check']
        assert len(train)==194 and len(check)==11
        assert all(r.get("year",0)<=2020 and r.get("filed","")<'2021' for r in train)
        cfg=dict(code=sha(ROOT/'guidance_real.py'),source=INITIAL.name,passages=sha(INITIAL/'passages.json'),
                 rare=sha(INITIAL/'rare-sec.json'),labels=LABELS,lr=[2e-5,3e-4],epochs=6,length=LENGTH,batch=BATCH,
                 model=MODEL,revision=REVISION,seeds=SEEDS,source_kind='SEC only, provisional',n=len(train))
        save(run/'config.json',cfg)
        record(run,'start',**cfg)
        tests=parts['validation']+parts['new_companies']+parts['probe']
        f,m,_,tokens=encode(run,[r['text'] for r in train+tests])
        y=[r['label'] for r in train]
        results={}
        for seed in SEEDS:
            trial=f'tuned-{seed}'
            results[trial]=tune(run,seed,f,m,tokens,y,parts)
            model=Reader(run,seed)
            pred=model.predict([r['text'] for r in tests])
            report=json.loads((run/(trial+'.json')).read_text())
            np.testing.assert_array_equal(pred,[v for k in ('validation','new_companies','probe') for v in report[k]['predictions'].values()])
            results[trial]['rare_check']=score(run,trial+'-rare',model,dict(rare_check=check))['rare_check']
            del model
        save(run/'scores.json',results)
        record(run,'complete',results=results)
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
    for epoch in range(1,7):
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




