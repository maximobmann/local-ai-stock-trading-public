"""Checks for the SEC reader that run without the transformer installation."""
import json
import unittest

from train_filings import DATA, HEADER, LABELS, UNSEEN, clean, prepare


class EventTests(unittest.TestCase):
    def test_strip_codes_and_headings(self):
        for fragment in ("Item 2.02 Results of Operations and Financial Condition",
                         "ITEM 5 . 02(b) Departure of Directors or Certain Officers",
                         "(e) Compensatory Arrangements of Certain Officers",
                         "Item 5.07 Submission of Matters to a Vote of Security Holders",
                         "Item 1.01 Entry into a Material Definitive Agreement",
                         "Departure of Director or Certain Officers", "Regulation Fair Disclosure",
                         "Submission of Matters to a Vote of Shareholders", "Entry into a Material Contract",
                         "Item 7.01 Regulation FD Disclosure", "8.01 Other Events"):
            with self.subTest(text=fragment):
                self.assertEqual(clean(fragment + ". A company announced a change."), "A company announced a change")

    def test_empty_and_repeated_and_future(self):
        text = "The chief executive officer has decided to retire effective July 10 2019."
        def row(key, filed, body):
            return dict(id=key, filed=filed, text=body, company="MSFT")
        parts, counts = prepare([row("b", "2022-02-01", text.replace("2019", "2022")),
                                 row("a", "2019-04-02", text),
                                 row("c", "2019-01-01", "3 . 3"),
                                 row("d", "2023-02-01", text),
                                 row("e", "2025-01-01", text)])
        self.assertEqual([r["id"] for r in parts["train"]], ["a"])
        self.assertFalse(parts["validation"])
        self.assertEqual(counts, dict(repeats=1, unusable=1, reserved=2))

    def test_real_split(self):
        rows = list(map(json.loads, DATA.read_text(encoding="utf8").splitlines()))
        parts, counts = prepare(rows)
        self.assertEqual(sum(map(len, parts.values())) + sum(counts.values()), len(rows))
        seen = set()
        for name, group in parts.items():
            self.assertEqual(set(LABELS), {r["kind"] for r in group})
            for row in group:
                self.assertNotIn(row["id"], seen)
                seen.add(row["id"])
                self.assertLess(row["filed"], "2023")
                self.assertEqual(row["filed"] < "2021", name == "train")
                self.assertEqual(row["company"] in UNSEEN, name == "new_companies")
                self.assertIsNone(HEADER.search(row["text"]))


if __name__ == "__main__":
    unittest.main()
