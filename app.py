"""Stock screener web app. Run with:  streamlit run app.py
Reads the files made by screener.py (data/scores.csv, data/prices_raw.csv, tickers.csv,
and data/backtest_periods.csv after running `python screener.py backtest`)."""
import os

import numpy as np
import pandas as pd
import streamlit as st

DATA = "data"
st.set_page_config(page_title="Stock Screener", layout="wide")


@st.cache_data
def load():
    sc = pd.read_csv(f"{DATA}/scores.csv", parse_dates=["fye"])
    px = pd.read_csv(f"{DATA}/prices_raw.csv", index_col=0, parse_dates=True).sort_index()
    meta = pd.read_csv("tickers.csv") if os.path.exists("tickers.csv") else pd.DataFrame()
    return sc, px, meta


@st.cache_data
def build_table():
    sc, px, meta = load()
    latest = sc.sort_values("fye").groupby("ticker").tail(1).copy()
    last_px = px.ffill().iloc[-1]
    latest["price"] = latest["ticker"].map(last_px)
    latest["mcap"] = latest["price"] * latest["shares"]
    latest["ev"] = latest["mcap"] + latest["total_debt"] - latest["cash"]
    latest["ey"] = latest["ebit"] / latest["ev"]  # enterprise yield = EBIT / EV
    latest["pe"] = latest["mcap"] / latest["net_income"].where(latest["net_income"] > 0)
    latest = latest[(latest["mcap"] > 0) & (latest["ev"] > 0)]
    # drop stale companies (latest fiscal year more than ~18 months old)
    latest = latest[latest["fye"] >= pd.Timestamp.today() - pd.Timedelta(days=550)]
    if not meta.empty and "ticker" in meta.columns:
        extra = [c for c in ("name", "sector") if c in meta.columns]
        latest = latest.merge(meta[["ticker"] + extra], on="ticker", how="left")
    return latest, px.index[-1]


if not os.path.exists(f"{DATA}/scores.csv") or not os.path.exists(f"{DATA}/prices_raw.csv"):
    st.error("Run `python screener.py fetch` and `python screener.py score` first.")
    st.stop()

df, price_date = build_table()

st.title("Stock Screener")
st.caption(f"{len(df):,} companies. Prices as of {price_date.date()}. "
           "Data from Yahoo Finance via yfinance: spot-check before relying on it.")

tab1, tab2 = st.tabs(["Screener", "Backtest"])

with tab1:
    with st.sidebar:
        st.header("Filters")
        min_f = st.slider("Min Piotroski F-score", 0, 9, 7)
        max_m = st.number_input("Max Beneish M-score (lower = safer)", value=-1.78, step=0.1)
        min_ey = st.number_input("Min enterprise yield (%)", value=0.0, step=1.0)
        max_pe = st.number_input("Max P/E", value=50.0, step=1.0)
        min_mcap = st.number_input("Min market cap ($M)", value=300.0, step=50.0)
        need_scores = st.checkbox("Require both scores to be available", value=True)
        if "sector" in df.columns:
            sectors = sorted(df["sector"].dropna().unique())
            chosen = st.multiselect("Sectors (empty = all)", sectors)
        else:
            chosen = []

    out = df
    if need_scores:
        out = out[out["f_score"].notna() & out["m_score"].notna()]
    out = out[(out["f_score"].fillna(-1) >= min_f)
              & (out["m_score"].fillna(99) < max_m)
              & (out["ey"] * 100 >= min_ey)
              & (out["pe"] <= max_pe)
              & (out["mcap"] >= min_mcap * 1e6)]
    if chosen:
        out = out[out["sector"].isin(chosen)]
    out = out.sort_values("ey", ascending=False)

    view = pd.DataFrame({
        "Ticker": out["ticker"],
        "Name": out["name"] if "name" in out.columns else "",
        "Sector": out["sector"] if "sector" in out.columns else "",
        "Fiscal year end": out["fye"].dt.date,
        "Price": out["price"].round(2),
        "Mkt cap ($M)": (out["mcap"] / 1e6).round(0),
        "P/E": out["pe"].round(1),
        "Ent. yield %": (out["ey"] * 100).round(1),
        "F-score": out["f_score"],
        "M-score": out["m_score"].round(2),
    })
    st.subheader(f"{len(view):,} companies match")
    st.dataframe(view, hide_index=True, height=600)
    st.download_button("Download results (CSV)", view.to_csv(index=False), "screen_results.csv", "text/csv")

with tab2:
    path = f"{DATA}/backtest_periods.csv"
    if not os.path.exists(path):
        st.info("Run `python screener.py backtest` to create backtest results.")
    else:
        bt = pd.read_csv(path, parse_dates=["start", "end"])
        curve = pd.DataFrame({
            "Strategy": (1 + bt["strategy"]).cumprod(),
            "Equal-weight benchmark": (1 + bt["benchmark"]).cumprod(),
        }, index=bt["end"])
        st.line_chart(curve)
        st.warning("This backtest covers only about 2 years and uses Yahoo data that excludes "
                   "delisted companies, so it is a pipeline test, not evidence the strategy works.")
        st.dataframe(bt, hide_index=True)
        picks = f"{DATA}/backtest_picks.csv"
        if os.path.exists(picks):
            with st.expander("Companies picked at each rebalance"):
                st.dataframe(pd.read_csv(picks), hide_index=True)
