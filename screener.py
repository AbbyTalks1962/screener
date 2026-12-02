#!/usr/bin/env python3
"""
screener.py - fundamentals screener + simple backtest using yfinance data.

Setup:   pip install yfinance pandas numpy lxml requests
Usage:
  python screener.py universe    # (optional) build tickers.csv from the S&P 1500 via Wikipedia
  python screener.py fetch       # download statements + prices (resumable, cached in ./data)
  python screener.py score       # compute Piotroski F-score and Beneish M-score -> data/scores.csv
  python screener.py backtest    # quarterly-rebalanced backtest -> data/backtest_*.csv
  python screener.py all         # fetch + score + backtest

tickers.csv needs one column named "ticker" (or "Symbol"). For ~2000 names you can
export a list from the Nasdaq stock screener or your broker and save it as tickers.csv.

Limits (yfinance): only ~4 annual statements per company, so you get up to 3 scored
fiscal years per company. The backtest therefore covers only ~2 years. Treat it as a
pipeline test, not as evidence a strategy works. See notes at the bottom of the chat.
"""
import argparse
import json
import operator
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import numpy as np
import pandas as pd

DATA = "data"
CACHE = os.path.join(DATA, "fundamentals")
TICKERS = "tickers.csv"
PRICES_RAW = os.path.join(DATA, "prices_raw.csv")   # split-adjusted close (for market cap)
PRICES_ADJ = os.path.join(DATA, "prices_adj.csv")   # dividend+split adjusted (for returns)
FUND = os.path.join(DATA, "fundamentals.csv")
SCORES = os.path.join(DATA, "scores.csv")

# Row labels as they appear in yfinance statements; first match wins.
FIELDS = {
    "income": {
        "sales": ["Total Revenue", "Operating Revenue"],
        "cogs": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
        "gross_profit": ["Gross Profit"],
        "sga": ["Selling General And Administration"],
        "net_income": ["Net Income", "Net Income Common Stockholders",
                       "Net Income From Continuing Operation Net Minority Interest"],
        "ebit": ["EBIT", "Operating Income"],
        "dep_inc": ["Reconciled Depreciation"],
    },
    "balance": {
        "total_assets": ["Total Assets"],
        "current_assets": ["Current Assets"],
        "current_liab": ["Current Liabilities"],
        "receivables": ["Accounts Receivable", "Receivables", "Gross Accounts Receivable"],
        "ppe": ["Net PPE"],
        "lt_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
        "total_debt": ["Total Debt"],
        "cash": ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"],
        "shares": ["Ordinary Shares Number", "Share Issued"],
    },
    "cashflow": {
        "cfo": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
        "dep_cf": ["Depreciation And Amortization", "Depreciation Amortization Depletion"],
    },
}
FIELD_NAMES = [k for grp in FIELDS.values() for k in grp]


# ----------------------------------------------------------------------------
# Universe
# ----------------------------------------------------------------------------
def load_tickers():
    df = pd.read_csv(TICKERS)
    col = next((c for c in df.columns if str(c).strip().lower() in ("ticker", "symbol")), df.columns[0])
    t = df[col].astype(str).str.strip().str.upper().str.replace("/", "-", regex=False)
    t = t[t.str.match(r"^[A-Z0-9\.\-]{1,12}$")]
    return sorted(set(t))


def build_universe(n=2000, exclude_financials=True):
    """Top-n US-listed companies by market cap from the Nasdaq screener (needs internet).
    Falls back to the S&P 1500 from Wikipedia if the Nasdaq endpoint is unavailable."""
    import requests
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25000&offset=0&download=true"
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    try:
        rows = requests.get(url, headers=headers, timeout=60).json()["data"]["rows"]
        df = pd.DataFrame(rows)
        df["mcap"] = pd.to_numeric(df["marketCap"].astype(str).str.replace(",", "", regex=False),
                                   errors="coerce")
        df = df[df["mcap"] > 0]
        df = df[df["symbol"].str.match(r"^[A-Z]{1,5}$", na=False)]  # drops preferreds, warrants, units
        if exclude_financials and "sector" in df.columns:
            df = df[df["sector"].astype(str).str.lower() != "finance"]  # F/M-scores don't suit banks
        df = df.sort_values("mcap", ascending=False).head(n)
        df[["symbol", "name", "sector", "mcap"]].rename(columns={"symbol": "ticker"}).to_csv(TICKERS, index=False)
        print(f"Wrote {len(df)} tickers to {TICKERS} (largest by market cap).")
    except Exception as e:
        print(f"Nasdaq screener failed ({e!r}); falling back to S&P 1500 from Wikipedia.")
        _wiki_universe()


def _wiki_universe():
    import io
    import requests
    pages = ["List_of_S%26P_500_companies", "List_of_S%26P_400_companies", "List_of_S%26P_600_companies"]
    headers = {"User-Agent": "Mozilla/5.0 (personal screener script)"}
    syms = set()
    for p in pages:
        html = requests.get(f"https://en.wikipedia.org/wiki/{p}", headers=headers, timeout=30).text
        for tbl in pd.read_html(io.StringIO(html)):
            col = next((c for c in tbl.columns
                        if str(c).lower() in ("symbol", "ticker symbol", "ticker")), None)
            if col is not None and len(tbl) > 100:
                syms.update(tbl[col].astype(str).str.strip().str.replace(".", "-", regex=False))
                break
    pd.DataFrame({"ticker": sorted(syms)}).to_csv(TICKERS, index=False)
    print(f"Wrote {len(syms)} tickers to {TICKERS}. Add more rows yourself to reach ~2000.")


# ----------------------------------------------------------------------------
# Fetching
# ----------------------------------------------------------------------------
def _pick(df, names, col):
    if df is None or df.empty or col not in df.columns:
        return np.nan
    for n in names:
        if n in df.index:
            v = df.loc[n, col]
            if pd.notna(v):
                return float(v)
    return np.nan


def fetch_one(ticker, retries=3):
    import yfinance as yf
    path = os.path.join(CACHE, f"{ticker}.json")
    if os.path.exists(path):
        return ticker, "cached"
    saw_error = False
    for attempt in range(retries):
        try:
            t = yf.Ticker(ticker)
            stm = {"income": t.income_stmt, "balance": t.balance_sheet, "cashflow": t.cashflow}
            inc = stm["income"]
            if inc is None or inc.empty:
                time.sleep(1.5 * (attempt + 1))
                continue
            rows = []
            for col in inc.columns:
                row = {"ticker": ticker, "fye": pd.Timestamp(col).strftime("%Y-%m-%d")}
                for grp, fields in FIELDS.items():
                    for name, labels in fields.items():
                        row[name] = _pick(stm[grp], labels, col)
                rows.append(row)
            with open(path, "w") as f:
                json.dump(rows, f)
            return ticker, "ok"
        except Exception as e:  # rate limit / network: do NOT write a marker, retry later
            saw_error = True
            time.sleep(3 * (attempt + 1) + random.random())
    if not saw_error:  # consistently empty -> genuinely no data; remember that
        with open(path, "w") as f:
            json.dump([], f)
        return ticker, "no_data"
    return ticker, "failed"


def fetch_fundamentals(tickers, workers=4):
    os.makedirs(CACHE, exist_ok=True)
    counts, failed, done = {}, [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_throttled, t) for t in tickers]
        for fut in as_completed(futs):
            tk, status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                failed.append(tk)
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(tickers)}  {counts}")
    print("Fundamentals:", counts)
    if failed:
        with open(os.path.join(DATA, "failed.txt"), "w") as f:
            f.write("\n".join(failed))
        print(f"{len(failed)} failed (rate limits?). Re-run `fetch` later; cached ones are skipped.")

    rows = []
    for fn in os.listdir(CACHE):
        if fn.endswith(".json"):
            with open(os.path.join(CACHE, fn)) as f:
                rows.extend(json.load(f))
    pd.DataFrame(rows).to_csv(FUND, index=False)
    print(f"Saved {len(rows)} company-year rows to {FUND}")


def _throttled(ticker):
    time.sleep(random.uniform(0.2, 0.8))
    return fetch_one(ticker)


def fetch_prices(tickers, years=5, batch=100):
    import yfinance as yf
    start = (date.today() - timedelta(days=365 * years + 30)).isoformat()
    raw_parts, adj_parts = [], []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        df = yf.download(chunk, start=start, auto_adjust=False, progress=False,
                         group_by="column", threads=True)
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            raw_parts.append(df["Close"])
            adj_parts.append(df["Adj Close"])
        else:
            raw_parts.append(df[["Close"]].rename(columns={"Close": chunk[0]}))
            adj_parts.append(df[["Adj Close"]].rename(columns={"Adj Close": chunk[0]}))
        print(f"  prices {min(i + batch, len(tickers))}/{len(tickers)}")
        time.sleep(2)
    for parts, path in ((raw_parts, PRICES_RAW), (adj_parts, PRICES_ADJ)):
        px = pd.concat(parts, axis=1)
        px = px.loc[:, ~px.columns.duplicated()]
        px.to_csv(path)
    print("Saved prices.")


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
def div(a, b):
    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def _cmp(a, b, op):
    return None if (pd.isna(a) or pd.isna(b)) else int(op(a, b))


def _gp(r):
    return r["gross_profit"] if pd.notna(r["gross_profit"]) else r["sales"] - r["cogs"]


def piotroski(c, p):
    """Standard 9-point F-score (ROA uses year-end assets). NaN unless all 9 tests computable."""
    roa_c, roa_p = div(c["net_income"], c["total_assets"]), div(p["net_income"], p["total_assets"])
    lev_c, lev_p = div(c["lt_debt"], c["total_assets"]), div(p["lt_debt"], p["total_assets"])
    cr_c, cr_p = div(c["current_assets"], c["current_liab"]), div(p["current_assets"], p["current_liab"])
    gm_c, gm_p = div(_gp(c), c["sales"]), div(_gp(p), p["sales"])
    at_c, at_p = div(c["sales"], c["total_assets"]), div(p["sales"], p["total_assets"])
    cfo_ta = div(c["cfo"], c["total_assets"])
    tests = [
        _cmp(roa_c, 0, operator.gt),                 # 1 ROA > 0
        _cmp(c["cfo"], 0, operator.gt),              # 2 CFO > 0
        _cmp(roa_c, roa_p, operator.gt),             # 3 ROA improving
        _cmp(cfo_ta, roa_c, operator.gt),            # 4 CFO > net income (accruals)
        _cmp(lev_c, lev_p, operator.lt),             # 5 leverage falling
        _cmp(cr_c, cr_p, operator.gt),               # 6 current ratio rising
        _cmp(c["shares"], p["shares"], operator.le), # 7 no dilution
        _cmp(gm_c, gm_p, operator.gt),               # 8 gross margin rising
        _cmp(at_c, at_p, operator.gt),               # 9 asset turnover rising
    ]
    ok = [t for t in tests if t is not None]
    return (float(sum(ok)) if len(ok) == 9 else np.nan), len(ok)


def beneish(c, p):
    """8-variable Beneish M-score. Securities omitted from AQI. > about -1.78 = flag."""
    gm = lambda r: div(_gp(r), r["sales"])
    dsri = div(div(c["receivables"], c["sales"]), div(p["receivables"], p["sales"]))
    gmi = div(gm(p), gm(c))
    aqi = div(1 - div(c["current_assets"] + c["ppe"], c["total_assets"]),
              1 - div(p["current_assets"] + p["ppe"], p["total_assets"]))
    sgi = div(c["sales"], p["sales"])
    depi = div(div(p["dep"], p["dep"] + p["ppe"]), div(c["dep"], c["dep"] + c["ppe"]))
    sgai = div(div(c["sga"], c["sales"]), div(p["sga"], p["sales"]))
    lvgi = div(div(c["current_liab"] + c["lt_debt"], c["total_assets"]),
               div(p["current_liab"] + p["lt_debt"], p["total_assets"]))
    tata = div(c["net_income"] - c["cfo"], c["total_assets"])
    parts = [dsri, gmi, aqi, sgi, depi, sgai, lvgi, tata]
    if any(pd.isna(x) for x in parts):
        return np.nan
    return (-4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi
            + 0.115 * depi - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)


def compute_scores(fund):
    fund = fund.copy()
    fund["lt_debt"] = fund["lt_debt"].fillna(0.0)       # no debt line usually means no debt
    fund["total_debt"] = fund["total_debt"].fillna(0.0)
    fund["dep"] = fund["dep_cf"].fillna(fund["dep_inc"])
    fund["fye"] = pd.to_datetime(fund["fye"])
    keep = ["ebit", "net_income", "sales", "total_debt", "cash", "shares"]
    out = []
    for tk, g in fund.sort_values("fye").groupby("ticker"):
        rows = g.to_dict("records")
        for i in range(1, len(rows)):
            c, p = rows[i], rows[i - 1]
            if not 330 <= (c["fye"] - p["fye"]).days <= 400:
                continue
            f, n = piotroski(c, p)
            out.append({"ticker": tk, "fye": c["fye"], "f_score": f, "f_tests_ok": n,
                        "m_score": beneish(c, p), **{k: c[k] for k in keep}})
    return pd.DataFrame(out)


def run_score():
    fund = pd.read_csv(FUND)
    sc = compute_scores(fund)
    sc.to_csv(SCORES, index=False)
    print(f"{len(sc)} scored company-years for {sc.ticker.nunique()} tickers -> {SCORES}")
    print(f"  F-score available: {sc.f_score.notna().mean():.0%}   M-score available: {sc.m_score.notna().mean():.0%}")


# ----------------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------------
def _read_prices(path):
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def run_backtest(lag_days=90, top_n=25, min_f=7, max_m=-1.78, cost_bps=10):
    sc = pd.read_csv(SCORES, parse_dates=["fye"])
    raw, adj = _read_prices(PRICES_RAW), _read_prices(PRICES_ADJ)
    sc["avail"] = sc["fye"] + pd.Timedelta(days=lag_days)  # when the numbers would be public
    sc = sc.sort_values(["ticker", "avail"])

    start = max(sc["avail"].min(), raw.index.min())
    end = raw.index.max()
    dates = list(pd.date_range(start, end, freq="QS"))
    if len(dates) < 2:
        sys.exit("Not enough history to backtest. Fetch more tickers or lower --lag.")
    trading = [raw.index[raw.index.searchsorted(d)] for d in dates if raw.index.searchsorted(d) < len(raw)]
    trading = sorted(set(trading)) + ([end] if trading[-1] != end else [])

    results, picks_log = [], []
    for d0, d1 in zip(trading[:-1], trading[1:]):
        known = sc[sc["avail"] <= d0].groupby("ticker").tail(1)
        known = known[known["fye"] >= d0 - pd.Timedelta(days=550)].copy()  # drop stale data
        known["price"] = known["ticker"].map(raw.loc[d0])
        known["mcap"] = known["price"] * known["shares"]
        known["ev"] = known["mcap"] + known["total_debt"] - known["cash"]
        known = known[(known["mcap"] > 0) & (known["ev"] > 0)]
        known["ey"] = known["ebit"] / known["ev"]                  # enterprise yield
        known["pe"] = known["mcap"] / known["net_income"].where(known["net_income"] > 0)

        r = (adj.loc[d1] / adj.loc[d0] - 1)                         # total return incl. dividends
        known["ret"] = known["ticker"].map(r)
        known = known.dropna(subset=["ret", "ey"])
        if known.empty:
            continue

        sel = known[(known["f_score"] >= min_f) & (known["m_score"] < max_m) & (known["ey"] > 0)]
        sel = sel.sort_values("ey", ascending=False).head(top_n)
        strat = sel["ret"].mean() - cost_bps / 1e4 if len(sel) else 0.0  # cash if nothing qualifies
        results.append({"start": d0.date(), "end": d1.date(), "n_universe": len(known),
                        "n_held": len(sel), "strategy": strat, "benchmark": known["ret"].mean()})
        for _, row in sel.iterrows():
            picks_log.append({"rebalance": d0.date(), "ticker": row["ticker"], "ey": row["ey"],
                              "pe": row["pe"], "f": row["f_score"], "m": row["m_score"], "ret": row["ret"]})

    res = pd.DataFrame(results)
    if res.empty:
        sys.exit("No periods produced results. Check that scores.csv and prices overlap.")
    res.to_csv(os.path.join(DATA, "backtest_periods.csv"), index=False)
    pd.DataFrame(picks_log).to_csv(os.path.join(DATA, "backtest_picks.csv"), index=False)

    days = (pd.Timestamp(res["end"].iloc[-1]) - pd.Timestamp(res["start"].iloc[0])).days
    print(res.to_string(index=False, formatters={"strategy": "{:.1%}".format, "benchmark": "{:.1%}".format}))
    for col in ("strategy", "benchmark"):
        cum = (1 + res[col]).prod() - 1
        ann = (1 + cum) ** (365 / days) - 1 if days > 0 else np.nan
        print(f"{col:>10}: cumulative {cum:.1%}   annualized {ann:.1%}")
    print(f"Backtest spans {days/365:.1f} years: far too short to draw conclusions.")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["universe", "fetch", "score", "backtest", "all"])
    ap.add_argument("--lag", type=int, default=90, help="days after fiscal year-end before data is 'known'")
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--min-f", type=float, default=7)
    ap.add_argument("--max-m", type=float, default=-1.78)
    ap.add_argument("--cost-bps", type=float, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=2000, help="universe size for `universe`")
    ap.add_argument("--include-financials", action="store_true", help="keep banks/insurers in the universe")
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)

    if a.cmd == "universe":
        build_universe(a.n, not a.include_financials)
    if a.cmd in ("fetch", "all"):
        tk = load_tickers()
        print(f"{len(tk)} tickers")
        fetch_fundamentals(tk, workers=a.workers)
        fetch_prices(tk)
    if a.cmd in ("score", "all"):
        run_score()
    if a.cmd in ("backtest", "all"):
        run_backtest(a.lag, a.top_n, a.min_f, a.max_m, a.cost_bps)


if __name__ == "__main__":
    main()
