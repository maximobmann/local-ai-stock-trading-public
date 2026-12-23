"""Offline checks for the price experiments and provisional guidance reader."""
import unittest
import json
import numpy as np
import pandas as pd
from test_train import fake_prices
from price_study import make_table, allocate, NAMES, t
from price_risk import CANDIDATES
from guidance_cues import INITIAL, cues
from train_guidance import dataset

class PriceChecks(unittest.TestCase):
    def test_future_does_not_enter_decision(self):
        df=fake_prices(380)
        date=sorted(df.date.unique())[330]
        modified=df.copy()
        modified.loc[modified.date>sorted(df.date.unique())[331],['open','close','adj_close','volume']]*=1.5
        x,y=[make_table(p)[0] for p in (df,modified)]
        known=[c for c in x if c not in ('target','exit2','exit_date')]
        pd.testing.assert_frame_equal(x.loc[x.date<=date,known],y.loc[y.date<=date,known])
        self.assertFalse(np.allclose(x.loc[x.date==date,'target'],y.loc[y.date==date,'target']))
        for cols,_ in CANDIDATES.values():
            self.assertTrue(set(cols).issubset(set(known)|{'single'}))

    def test_horizon_exit(self):
        df=fake_prices(340)
        for h in [1,5,10]:
            frame,op,_=make_table(df,h)
            r=frame.iloc[0]
            i=op.index.get_loc(r.date)
            self.assertEqual(r.exit_date,op.index[i+1+h])
            self.assertAlmostEqual(r.target,op[r.symbol].iloc[i+1+h]/op[r.symbol].iloc[i+1]-1)

    def test_exposure(self):
        for a in [np.ones(len(NAMES)),np.zeros(len(NAMES)),np.linspace(-1,1,len(NAMES))]:
            w=allocate(a)
            self.assertTrue((w>=0).all() and (w<=.10).all() and w.sum()<=.9000001)
            for sector in set(t.SECTOR.values()):
                self.assertLessEqual(sum(v for name,v in zip(NAMES,w) if t.SECTOR[name]==sector),.2500001)
            self.assertTrue((w[a<=.002]==0).all())

class GuidanceChecks(unittest.TestCase):
    def test_separation(self):
        parts,_=dataset()
        train=parts['train']
        val=parts['validation']+parts['new_companies']
        self.assertTrue(all(r['filed']<'2021' for r in train))
        self.assertTrue(all('2021'<=r['filed']<'2023' for r in val))
        self.assertFalse({r['company'] for r in train}&{r['company'] for r in parts['new_companies']})
        self.assertFalse({r['text'] for r in train}&{r['text'] for r in val})
        drafts=json.loads((INITIAL.parent/'filings-extended-20261222-170146/guidance-review.json').read_text())
        self.assertFalse({r['id'] for r in train}&{r['id'] for r in drafts if r['label']})

    def test_reversal(self):
        self.assertIn('lower_near',cues('We cut our earnings forecast.'))
        self.assertNotIn('lower_near',cues('We did not cut our earnings forecast.'))
        self.assertIn('stop_near',cues('We are withdrawing our guidance.'))
        self.assertNotIn('stop_near',cues('The lawsuit was withdrawn.'))
