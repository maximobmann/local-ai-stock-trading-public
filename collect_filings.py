"""Download public company announcements (SEC form 8-K) to teach the news reader.

Double-click collect-reports.bat, which asks for the contact address the SEC wants from download programs.
The address is only ever sent to sec.gov and is not saved.

Saves data/filings.jsonl. Running it again continues where it stopped. Nothing filed from 2025 onward is
downloaded, so the final test period stays unseen. The SEC allows 10 requests a second; this makes at most 6.
"""
import collections
import gzip
import html
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "filings.jsonl"
FIRST, HOLDOUT = "2012-01-01", "2025-01-01"
PER_KIND = 8          # per company and kind of event, spread evenly over the years
MOST_BYTES = 700_000  # the announcement comes first in the file; pictures and spreadsheets follow
SECONDS_APART = 1 / 6

# Forty large companies from every sector, picked by hand for this pilot. Not a full or past S&P 500 list.
COMPANIES = """AAPL MSFT NVDA INTC CSCO ORCL IBM TXN GOOGL DIS NFLX VZ AMZN HD NKE SBUX MCD TGT WMT COST KO PEP PG
JNJ PFE MRK UNH ABT CAT HON BA UPS GE LMT XOM CVX NEE DUK AMT LIN""".split()

# The company's own item codes give a rough label. Filings mixing different events are skipped.
KINDS = {
    "earnings": [{"2.02"}, {"2.02", "7.01"}],
    "leadership": [{"5.02"}],
    "agreement": [{"1.01"}, {"1.01", "2.03"}],
    "shareholder_vote": [{"5.07"}],
    "other_news": [{"8.01"}, {"7.01"}, {"7.01", "8.01"}],
}


class Refused(Exception):
    """The SEC said no. Everything stops; nothing is retried."""


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None  # never carry the contact address to another site


opener = urllib.request.build_opener(NoRedirects)
gate, next_slot, stop = threading.Lock(), [0.0], threading.Event()


def get(url, most=None):
    if urllib.parse.urlsplit(url).hostname not in ("www.sec.gov", "data.sec.gov"):
        raise ValueError(f"Not an SEC address: {url}")
    for attempt in range(4):
        with gate:
            wait = next_slot[0] - time.monotonic()
            next_slot[0] = max(next_slot[0], time.monotonic()) + SECONDS_APART
        time.sleep(max(0, wait))
        if stop.is_set():
            raise Refused("stopped")
        request = urllib.request.Request(url, headers={
            "User-Agent": os.environ["SEC_CONTACT"], "Accept-Encoding": "identity" if most else "gzip"})
        try:
            with opener.open(request, timeout=30) as reply:
                body = reply.read(most) if most else reply.read()
                return gzip.decompress(body) if reply.headers.get("Content-Encoding") == "gzip" else body
        except urllib.error.HTTPError as problem:
            if problem.code in (403, 429):
                stop.set()
                raise Refused(f"the SEC refused a request (code {problem.code})") from problem
            if problem.code < 500 or attempt == 3:
                raise
        except OSError:
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)


def kind_of(items):
    codes = set(items.split(",")) - {"9.01", ""}
    return next((kind for kind, sets in KINDS.items() if codes in sets), None)


def filings_of(ticker, cik):
    history = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))["filings"]
    pages = [history["recent"]] + [
        json.loads(get("https://data.sec.gov/submissions/" + f["name"])) for f in history["files"]
        if f["filingTo"] >= FIRST and f["filingFrom"] < HOLDOUT]
    found = {kind: [] for kind in KINDS}
    for page in pages:
        for form, day, accepted, items, number in zip(page["form"], page["filingDate"], page["acceptanceDateTime"],
                                                      page["items"], page["accessionNumber"]):
            kind = kind_of(items) if form == "8-K" and FIRST <= day < HOLDOUT else None
            if kind:
                found[kind].append({"id": number, "company": ticker, "cik": cik, "filed": day,
                                    "accepted": accepted, "items": items, "kind": kind})
    chosen = []
    for group in found.values():
        group.sort(key=lambda f: f["accepted"])
        count = min(PER_KIND, len(group))
        chosen += [group[(2 * i + 1) * len(group) // (2 * count)] for i in range(count)]
    return chosen


def plain(markup):
    markup = re.sub(r"(?is)<(script|style|title|ix:header)\b.*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<(br|/p|/div|/tr|/h\d|/li)\b[^>]*>", "\n", markup)
    text = html.unescape(re.sub(r"(?s)<[^>]*>", " ", markup))
    text = re.sub(r"[^\S\n]+", " ", text.replace("\u200b", ""))
    return re.sub(r"\s*\n\s*", "\n", text).strip()


ITEM = re.compile(r"(?im)^\W*item\s*\d\s*\.\s*\d\d\b\.?")
TITLES = re.compile(r"(?i)results of operations and financial condition|regulation fd disclosure|other events|"
                    r"entry into a material definitive agreement|submission of matters to a vote of security holders|"
                    r"departure of directors[^.\n]*(\n[^.\n]*(officers|arrangements)[^.\n]*)*|"
                    r"creation of a direct financial obligation[^.\n]*(\n[^.\n]*arrangement[^.\n]*)*")


def announcement(raw):
    """The press release if there is one, otherwise the form's own words, without the giveaway headings."""
    form = release = ""
    for part in raw.split("<DOCUMENT>")[1:]:
        kind = re.search(r"<TYPE>([^\s<]+)", part)
        body = re.search(r"(?is)<TEXT>(.*?)(</TEXT>|\Z)", part)
        if not kind or not body:
            continue
        if kind[1] == "8-K" and not form:
            form = plain(body[1])
        elif kind[1].startswith("EX-99") and not release:
            release = plain(body[1])
    start = ITEM.search(form)
    form = form[start.end():] if start else ""
    form = re.split(r"(?im)^\W*(?:item\s*9\s*\.\s*01|signatures?\b)", form)[0]
    release = re.sub(r"(?im)^\W*(exhibit|ex)[\s\-]*99[\d.()a-z]*\W*$", "", release)
    form, release = (re.sub(r"\s+", " ", TITLES.sub(" ", ITEM.sub(" ", t))).strip(" .-\u2013\u2014")
                     for t in (form, release))
    return (release, "press release") if len(release) > 300 else (form, "form")


def download(filing):
    url = f"https://www.sec.gov/Archives/edgar/data/{filing['cik']}/{filing['id']}.txt"
    text, source = announcement(get(url, MOST_BYTES).decode("utf-8", "replace"))
    return {**filing, "source": source, "text": text[:6000], "url": url}


def main():
    if "@" not in os.environ.get("SEC_CONTACT", ""):
        sys.exit("No contact address given. Double-click collect-reports.bat and type one in.")
    OUT.parent.mkdir(exist_ok=True)
    saved = [json.loads(line) for line in OUT.read_text(encoding="utf-8").split("\n") if line] if OUT.exists() else []
    have = {f["id"] for f in saved}
    numbers = {row["ticker"]: row["cik_str"]
               for row in json.loads(get("https://www.sec.gov/files/company_tickers.json")).values()}
    known = [c for c in COMPANIES if c in numbers]
    if len(known) < len(COMPANIES):
        print("Not in the SEC's list, skipped:", *sorted(set(COMPANIES) - set(known)))
    print("Looking up", len(known), "companies...", flush=True)

    problems, kinds = [], collections.Counter(f["kind"] for f in saved)
    with ThreadPoolExecutor(6) as pool, open(OUT, "a", encoding="utf-8") as out:
        todo = [f for group in pool.map(lambda c: filings_of(c, numbers[c]), known) for f in group
                if f["id"] not in have]
        print(f"{len(have)} already saved, {len(todo)} to download", flush=True)

        def attempt(filing):
            try:
                return download(filing)
            except (OSError, ValueError) as problem:
                return f"{filing['id']}: {problem}"

        for done, result in enumerate(pool.map(attempt, todo), 1):
            if isinstance(result, str):
                problems.append(result)
            else:
                out.write(json.dumps(result) + "\n")
                out.flush()
                kinds[result["kind"]] += 1
            if done % 100 == 0:
                print(f"  {done} of {len(todo)}", flush=True)
    print("Finished. Saved so far:", dict(kinds))
    if problems:
        print(len(problems), "failed; running this again retries them:", *problems[:5], sep="\n  ")


if __name__ == "__main__":
    try:
        main()
    except Refused as problem:
        sys.exit(f"Stopped: {problem}. Everything saved so far is kept. Try again later.")
