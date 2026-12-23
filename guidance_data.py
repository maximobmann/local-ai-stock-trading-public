"""Build a price-blind provisional pilot. Use pre-2023 SEC extracts only."""
import re
import json
from train_filings import ROOT,RUNS,DATA,prepare,save

WORD=re.compile(r'\b(?:guidance|outlook|forecast(?:s|ing)?|project(?:s|ion|ions)|expect(?:s|ations)?|anticipates?)\b',re.I)
FOCUS=re.compile(r'\b(?:guidance|outlook|forecasts?)\b',re.I)
CHANGE=re.compile(r'\b(?:rais\w+|reaffirm\w+|reiterat\w+|increas\w+|lower\w*|maintain\w*|withdraw\w*|withdrew|reduc\w*|suspend\w*|unchanged|cut[s]?|decreas\w*|updat\w*|narrow\w*|no change|revis\w*)\b',re.I)
FIN=re.compile(r'\b(?:eps|revenue\w*|sales|earnings|profit\w*|income|margin\w*|cash flow|tax rate|operating expenses?)\b',re.I)
def focus(text):
    def score(m):
        left=text[max(0,m.start()-65):m.start()]
        right=text[m.end():m.end()+65]
        return (3*bool(FOCUS.fullmatch(m.group()))+3*bool(CHANGE.search(left[-48:]+' '+right[:35]))+
                2*bool(FIN.search(left+right))+bool(re.search(r'[\d%$]',right))-
                4*bool(re.search(r'(?i)forward.looking|regulat|government|on a conference call|professional guidance|accounting guidance',left+right)))
    hits=list(WORD.finditer(text))
    return max(hits,key=score).start() if hits else 0

def sample():
    parts,_=prepare(map(json.loads,DATA.read_text(encoding='utf8').splitlines()))
    old=json.loads((RUNS/'filings-extended-20261222-170146'/'guidance-review.json').read_text())
    skip={r['id'] for r in old if r['label']}
    out=[]
    for key,rows in parts.items():
        choices=[r for r in rows if r['id'] not in skip]
        if key=='train':
            choices=sorted(choices,key=lambda r:(not bool(FOCUS.search(r['text'])),not bool(WORD.search(r['text']) and r['kind'] in ['earnings','other_news']),r['filed']))[:200]
        for r in choices:
            s=re.sub(r'[\w.+-]+@[\w.-]+','[contact]',r['text'])
            p=focus(s)
            out.append(dict(id=r['id'],company=r['company'],filed=r['filed'],split=key,
                            text=s[max(0,p-110):p+185],pos=min(110,p),full=s))
    return out

if __name__=='__main__':
    import sys
    rows=sample()
    for i,r in enumerate(rows):
        if int(sys.argv[1])<=i<int(sys.argv[2]):
            p=r['pos']
            print(i,r['company'],r['filed'][:4],r['text'][max(0,p-63):p+96].encode('ascii','replace').decode())


# Draft labels apply only to the focused passage. Default = no current change or forward guidance
# statement present in the extract. "Unclear" includes a new level without a prior comparable forecast.
DRAFTS={
    'raised': [9,31,32,41,58,59,63,66,69,80,81,83,84,93,102,213,246,303,311,313,335,336,369,371],
    'maintained':[1,6,7,10,17,23,24,25,26,34,45,53,54,56,65,70,86,88,154,156,170,171,188,
                  249,276,283,286,292,304,305,318,319,321,346,376],
    'unclear':[2,4,5,11,12,14,16,18,27,30,33,35,37,38,40,42,43,46,49,50,57,61,64,67,68,
               72,74,76,77,78,87,89,90,92,94,99,101,103,107,108,109,111,112,125,126,127,151,157,160,172,
               208,209,214,218,228,244,259,261,275,307,308,314,325,358,363,375,383]
}
METRICS={
    'earnings per share':[1,4,5,10,12,18,24,27,31,33,35,37,41,42,50,56,58,63,65,69,70,74,77,80,84,89,90,93,99,101,102,107,112,154,170,171,188,213,246,249,275,276,283,303,307,311,336],
    'revenue':[14,17,23,25,26,32,38,49,57,59,61,67,76,78,81,83,86,87,88,92,94,108,109,156,208,209,228,261,304,319,321,363,369],
    'operating expenses':[6,172], 'tax rate':[34,54,244], 'earnings growth':[7],
    'capital spending':[127,160], 'operating profit':[305], 'free cash flow':[376],
    'profit':[66], 'debt reduction':[259], 'deliveries':[358], 'production':[371], 'AFFO per share':[313]
}
def annotate():
    rows=sample()
    assert len(rows)==386 and rows[0]['company']=='INTC' and rows[213]['company']=='PFE'
    labels={i:k for k,v in DRAFTS.items() for i in v}
    assert len(labels)==sum(map(len,DRAFTS.values()))
    for i,r in enumerate(rows):
        r.pop('full')
        r.pop('pos')
        r['label']=labels.get(i,'absent')
        r['metric']=next((k for k,ids in METRICS.items() if i in ids),'unspecified' if i in labels else '')
        r['source']='provisional SEC excerpt'
        r['reviewed']=False
        r['period_hint']=' | '.join(dict.fromkeys(re.findall(
            r'(?i)\b(?:Q[1-4]\s*(?:FY\s*)?(?:20\d\d)?|(?:fiscal (?:year )?|full.year |fy\s*)20\d\d|(?:first|second|third|fourth).quarter(?: (?:fiscal )?20\d\d)?)\b',r['text']))) if i in labels else ''
    return rows
