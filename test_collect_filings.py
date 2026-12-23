"""Offline checks of the SEC collector. Run: .venv\\Scripts\\python.exe -m unittest"""
import io
import json
import os
import unittest
import urllib.error
from unittest import mock

import collect_filings as c

FILING = """<SEC-HEADER>ITEM INFORMATION: Results of Operations</SEC-HEADER>
<DOCUMENT><TYPE>8-K<TEXT><html><title>8-K</title><p>UNITED STATES cover page</p>
<p>Item&#160;2.02&#160; Results of Operations and Financial Condition.</p><p>Acme issued a release.</p>
<p>Item 9.01 Financial Statements and Exhibits</p><p>SIGNATURE</p></html></TEXT></DOCUMENT>
<DOCUMENT><TYPE>EX-99.1<TEXT><html><p>Exhibit 99.1</p><p>Acme cut its forecast &amp; sales fell.</p>%s</html></TEXT></DOCUMENT>"""


class Reply(io.BytesIO):
    headers = {}


class Checks(unittest.TestCase):
    def setUp(self):
        c.stop.clear()
        self.enterContext(mock.patch.dict(os.environ, {"SEC_CONTACT": "test@example.com"}))
        self.enterContext(mock.patch.object(c, "SECONDS_APART", 0))

    def test_press_release_is_used_without_headings(self):
        text, source = c.announcement(FILING % ("<p>More detail.</p>" * 40))
        self.assertEqual(source, "press release")
        self.assertTrue(text.startswith("Acme cut its forecast & sales fell. More detail."), text[:80])

    def test_form_is_used_when_the_release_is_missing(self):
        text, source = c.announcement(FILING % "")
        self.assertEqual((text, source), ("Acme issued a release", "form"))

    def test_mixed_events_are_skipped(self):
        self.assertEqual(c.kind_of("2.02,9.01"), "earnings")
        self.assertIsNone(c.kind_of("2.02,5.02,9.01"))
        self.assertIsNone(c.kind_of("9.01"))

    def test_nothing_from_the_final_test_period(self):
        days = ["2011-12-30", "2012-01-03", "2024-12-31", "2025-01-02", "2026-05-05"]
        page = {"form": ["8-K"] * 5, "filingDate": days, "acceptanceDateTime": days,
                "items": ["5.07"] * 5, "accessionNumber": days}
        body = json.dumps({"filings": {"recent": page, "files": []}}).encode()
        with mock.patch.object(c, "get", return_value=body):
            self.assertEqual([f["filed"] for f in c.filings_of("X", 1)], days[1:3])

    def test_address_goes_only_to_the_sec(self):
        with mock.patch.object(c.opener, "open") as site:
            for url in ("https://example.com/a", "https://www.sec.gov.example.com/a", "https://x@example.com/sec.gov"):
                self.assertRaises(ValueError, c.get, url)
            site.assert_not_called()
        self.assertIsNone(c.NoRedirects().redirect_request(None, None, 302, "", {}, "https://example.com"))

    def test_refusal_stops_everything(self):
        no = urllib.error.HTTPError("u", 403, "no", {}, None)
        with mock.patch.object(c.opener, "open", side_effect=no) as site:
            self.assertRaises(c.Refused, c.get, "https://www.sec.gov/a")
            self.assertRaises(c.Refused, c.get, "https://www.sec.gov/b")
            self.assertEqual(site.call_count, 1)

    def test_whole_run_and_resume(self):
        page = {"form": ["8-K", "4"], "filingDate": ["2020-01-02"] * 2, "acceptanceDateTime": ["2020-01-02"] * 2,
                "items": ["2.02,9.01", ""], "accessionNumber": ["0001-20-1", "0001-20-2"]}
        answers = {"company_tickers": {"0": {"ticker": "AAPL", "cik_str": 1}},
                   "submissions": {"filings": {"recent": page, "files": []}}}
        asked = []

        def site(request, timeout):
            asked.append(request.full_url)
            return Reply(next((json.dumps(v) for k, v in answers.items() if k in request.full_url), FILING % "").encode())

        folder = self.enterContext(__import__("tempfile").TemporaryDirectory())
        out = c.Path(folder) / "data" / "f.jsonl"
        with mock.patch.object(c, "OUT", out), mock.patch.object(c.opener, "open", side_effect=site), \
                mock.patch("builtins.print"):
            c.main()
            c.main()
        self.assertEqual([json.loads(x)["kind"] for x in out.read_text().splitlines()], ["earnings"])
        self.assertEqual(sum(u.endswith(".txt") for u in asked), 1)


if __name__ == "__main__":
    unittest.main()
