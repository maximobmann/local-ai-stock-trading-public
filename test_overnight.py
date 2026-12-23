"""Offline tests. No trading data, PyTorch or GPU are needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import overnight as runner
from night_data import apply_review, atomic, digest, read, metrics
from night_models import choose_price, price_folds


class OvernightTests(unittest.TestCase):
    def test_budget_and_queue(self):
        self.assertEqual(runner.budget(8),28800)
        for invalid in (0,-1,8.001,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                runner.budget(invalid)
        jobs=runner.queue(False)
        self.assertEqual(len(set(jobs)),10)
        self.assertEqual(jobs[-3:],["reader-1","reader-2","reader-3"])
        self.assertLess(jobs.index("price-tree"),jobs.index("price-check"))

    def test_selection_before_later_data(self):
        def candidate(years, gain, drop):
            return dict(rank=sum(years)/6, rank_years=dict(enumerate(years)),
                        ordinary=dict(net=gain,worst=drop))
        job=dict(tag="slow",cutoff="2021-01-01",scores=dict(
            slow=candidate([1]*4+[0]*2,120,.2),ridge=candidate([.1]*6,110,.18),
            equal=candidate([0]*6,100,.19)))
        self.assertEqual(choose_price([job]),"slow")
        job["scores"]["slow"]["ordinary"]["worst"]=.30
        self.assertEqual(choose_price([job]),"ridge")
        job["scores"]["slow"]=candidate([1]*3+[0]*3,120,.2)
        self.assertEqual(choose_price([job]),"ridge")
        job["scores"]["slow"]=candidate([1]*6,99,.2)
        self.assertEqual(choose_price([job]),"ridge")
        job["cutoff"]="2025-01-01"
        with self.assertRaises(ValueError):
            choose_price([job])

    def test_no_crossing_exits(self):
        frame=pd.DataFrame(dict(date=["2019-12-01","2019-12-30","2020-01-02"],
                                exit_date=["2019-12-09","2020-01-02","2020-01-10"]))
        year,train,valid=next(price_folds(frame,2020,2020))
        self.assertEqual(len(train),1)
        self.assertEqual(len(valid),1)
        self.assertLess(train.exit_date.max(),valid.date.min())

    def test_review_only_changes_label(self):
        rows=[dict(id="a",label="absent",text="body",split="later")]
        change=dict(id="a",label="cut",reviewed=True,text="replace",split="train")
        self.assertEqual(apply_review(rows,[change]),1)
        self.assertEqual(rows[0],dict(id="a",label="cut",reviewed=True,text="body",split="later"))
        for changes in [[change,change],[dict(change,reviewed=False)],[dict(change,id="b")],[dict(change,label="wrong")]]:
            with self.assertRaises(ValueError):
                apply_review(rows,changes)

    def test_missing_classes_are_not_perfect(self):
        score=metrics([dict(id="a",label="cut"),dict(id="b",label="raised")],["cut","cut"])
        self.assertAlmostEqual(score["f1"],1/3)
        self.assertEqual(score["classes"]["withdrawn"]["n"],0)

    def test_hashes_stop_resume_after_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            d=folder/"attempt"
            d.mkdir()
            atomic(d/"result.json", {"verified":42})
            item=dict(attempt=d.name,hashes={"result.json":digest(d/"result.json")})
            self.assertEqual(runner.verify_checkpoint(folder,item)["verified"],42)
            atomic(d/"result.json",{"verified":0})
            with self.assertRaises(ValueError):
                runner.verify_checkpoint(folder,item)

    def test_stop_timeout_and_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            with patch("overnight.time.time",return_value=25):
                self.assertEqual(runner.reason(folder,{"deadline":25}),"time limit")
                self.assertIsNone(runner.reason(folder,{"deadline":26}))
                (folder/"STOP").touch()
                self.assertEqual(runner.reason(folder,{"deadline":26}),"stopped")
            with runner.exclusive(folder/"lock"):
                with self.assertRaises(RuntimeError):
                    with runner.exclusive(folder/"lock"):
                        self.fail("duplicate session")
            with runner.exclusive(folder/"lock"):
                pass

