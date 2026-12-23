"""CPU workers. Keep later-date scores out of selection."""
import joblib
import numpy as np
from night_data import PRICES, atomic, read, guidance, metrics


def price_folds(frame, first, last):
    for year in range(first, last + 1):
        before = f"{year}-01-01"
        history = frame[frame.exit_date < before]
        check = frame[frame.date.str[:4] == str(year)]
        if history.empty or check.empty or history.exit_date.max() >= check.date.min():
            raise ValueError("Unsafe time split")
        yield year, history, check


def price_model(tag):
    from price_risk import CANDIDATES
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingRegressor
    if tag == "tree":
        return CANDIDATES["slow"][0], HistGradientBoostingRegressor(
            max_iter=60, learning_rate=.035, max_leaf_nodes=7, min_samples_leaf=250,
            l2_regularization=10, early_stopping=False, random_state=7)
    cols, alpha = CANDIDATES[tag]
    return cols, make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def fit_price(tag, history):
    cols, model = price_model(tag)
    y = history.target
    if tag != "ridge":
        y = y.clip(y.quantile(.01), y.quantile(.99))
    return cols, model.fit(history[cols], y)


def replay(frame, key, op, cl):
    from price_turnover import account
    return {name: account(frame, op, cl, key, 5, fee=fee, delay=delay)
            for name, fee, delay in (("ordinary", .002, 0), ("double", .004, 0), ("late", .002, 1))}


def price_job(tag, dest, later=False):
    import pandas as pd
    import train
    from price_study import make_table, stats
    end = "2025-01-01" if later else "2021-01-01"
    prices = pd.read_parquet(PRICES, filters=[("date", "<", end)])
    if prices.empty or prices.date.max() >= end or train.HOLDOUT != "2025-01-01":
        raise ValueError("Excluded dates found in price inputs")
    table, op, cl = make_table(prices)
    table["single"] = table.symbol.isin([k for k, v in train.SECTOR.items() if k != v]).astype(float)
    # Use all available original ridge history including the pre-252-session warmup.
    original, _ = train.build_table(prices)
    folds, log = [], []
    for year, history, check in price_folds(table, 2021 if later else 2015, 2024 if later else 2020):
        raw = original[original.exit_date < f"{year}-01-01"]
        x = check[["symbol", "date", "exit_date", "target", "risk", "market_vol"]].copy()
        x["average"] = raw.target.mean()
        for name in dict.fromkeys(["ridge", tag]):
            cols, model = fit_price(name, raw if name == "ridge" else history)
            x[name] = model.predict(check[cols])
        folds.append(x)
        log.append(dict(year=year, last_train_exit=history.exit_date.max(), first_decision=x.date.min()))
    scored = pd.concat(folds, ignore_index=True)
    if scored.exit_date.max() >= end:
        raise ValueError("Label outside window")
    scored.to_parquet(dest / "forecasts.parquet", index=False)
    summary = {}
    for key in dict.fromkeys([tag, "ridge", "equal"]):
        s = {} if key == "equal" else stats(scored, key)
        s.update(replay(scored, key, op, cl))
        summary[key] = s
    cols, model = fit_price(tag, original if tag == "ridge" else table)
    samples = table[cols].tail(42)
    path = dest / "model.joblib"
    joblib.dump(model, path)
    expected = model.predict(samples)
    np.testing.assert_allclose(joblib.load(path).predict(samples), expected, rtol=0, atol=1e-10)
    samples.assign(prediction=expected).to_parquet(dest / "sample.parquet", index=False)
    return dict(tag=tag, scores=summary, folds=log, features=cols,
                cutoff=end, last_exit=table.exit_date.max(), verified=len(samples),
                spy=train.hold_benchmark(op, scored))


def choose_price(results):
    # Each job reports only 2015-20 here, with completed exits strictly before 2021.
    eligible = {}
    for job in results:
        if job["cutoff"] != "2021-01-01":
            raise ValueError("Selection cannot use later data")
        name, scores = job["tag"], job["scores"]
        candidate, ref = scores[name], scores["ridge"]
        wins = sum(v > ref["rank_years"][y] for y, v in candidate["rank_years"].items())
        if (wins >= 4 and candidate["rank"] > ref["rank"] and
                candidate["ordinary"]["net"] > max(0, ref["ordinary"]["net"], scores["equal"]["ordinary"]["net"])
                and candidate["ordinary"]["worst"] < .30):
            eligible[name] = candidate["ordinary"]["net"]
    return max(eligible, key=eligible.get) if eligible else "ridge"


def guidance_job(dest, reviews):
    from guidance_cues import CueFeatures
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline, FeatureUnion
    from sklearn.linear_model import LogisticRegression
    groups, reviewed = guidance(reviews)
    training = groups["train"]
    x, y = [r["text"] for r in training], [r["label"] for r in training]
    scores = {}
    for name in ("words", "cues"):
        features = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        if name == "cues":
            features = FeatureUnion([("text", features),
                                     ("grammar", make_pipeline(CueFeatures(), DictVectorizer()))])
        clf = make_pipeline(features, LogisticRegression(alpha=.4, class_weight="balanced", max_iter=2000))
        clf.fit(x, y)
        path = dest / (name + ".joblib")
        joblib.dump(clf, path)
        restored = joblib.load(path)
        scores[name] = {}
        for group in ("dev", "later", "rare"):
            rows = groups[group]
            texts = [r["text"] for r in rows]
            pred = restored.predict(texts)
            np.testing.assert_array_equal(pred, clf.predict(texts))
            scores[name][group] = metrics(rows, pred)
    return dict(scores=scores, reviewed=reviewed, train=len(training), verified=True)

