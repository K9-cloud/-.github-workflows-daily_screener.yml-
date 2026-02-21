"""
US Stock Screener: Linear Regression Candles + UT Bot Alerts Confluence
========================================================================
Conditions (checked on previous trading day's daily close):
  1. Linear Regression Candles (Signal=7, LR Length=11) => BUY
  2. UT Bot Alerts (Key Value=2, ATR Period=1) => BUY
"""

import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests

# ─── Indicator Implementations ────────────────────────────────────────────────

def linreg(series: pd.Series, length: int) -> pd.Series:
    """Rolling linear regression endpoint (same as TradingView's linreg)."""
    result = np.full(len(series), np.nan)
    arr = series.values
    for i in range(length - 1, len(arr)):
        y = arr[i - length + 1 : i + 1]
        if np.any(np.isnan(y)):
            continue
        x = np.arange(length)
        slope, intercept = np.polyfit(x, y, 1)
        result[i] = slope * (length - 1) + intercept
    return pd.Series(result, index=series.index)


def linear_regression_candles(
    df: pd.DataFrame,
    lr_length: int = 11,
    signal_length: int = 7,
) -> pd.DataFrame:
    """
    Compute Linear Regression Candles.
    Returns DataFrame with lrc_open, lrc_close, lrc_high, lrc_low, signal, bull_signal.
    bull_signal = True when LRC close crosses above LRC open (or LRC candle is bullish
    AND signal line turns bullish).
    """
    lrc_open  = linreg(df["Open"],  lr_length)
    lrc_close = linreg(df["Close"], lr_length)
    lrc_high  = linreg(df["High"],  lr_length)
    lrc_low   = linreg(df["Low"],   lr_length)

    # EMA of the LRC close used as signal
    signal = lrc_close.ewm(span=signal_length, adjust=False).mean()

    # Bullish LRC candle: close >= open
    lrc_bull = lrc_close >= lrc_open

    # BUY: current candle is bullish AND signal turns up (current > previous)
    signal_up = signal > signal.shift(1)
    buy = lrc_bull & signal_up

    out = pd.DataFrame({
        "lrc_open":  lrc_open,
        "lrc_close": lrc_close,
        "lrc_high":  lrc_high,
        "lrc_low":   lrc_low,
        "signal":    signal,
        "lrc_bull":  lrc_bull,
        "signal_up": signal_up,
        "lrc_buy":   buy,
    })
    return out


def ut_bot_alerts(
    df: pd.DataFrame,
    key_value: float = 2.0,
    atr_period: int = 1,
) -> pd.DataFrame:
    """
    UT Bot Alerts implementation.
    Key Value (sensitivity) and ATR Period.
    BUY  signal: price crosses ABOVE the trailing stop (crossover).
    """
    close = df["Close"].astype(float)
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)

    # True Range
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    if atr_period == 1:
        atr = tr
    else:
        atr = tr.ewm(alpha=1 / atr_period, adjust=False).mean()

    n_loss = key_value * atr

    # Trailing stop using numpy for speed and correctness
    close_arr = close.values
    nl_arr    = n_loss.values
    trail_arr = close_arr.copy()

    for i in range(1, len(close_arr)):
        c  = close_arr[i]
        pt = trail_arr[i - 1]
        nl = nl_arr[i]
        if np.isnan(nl) or np.isnan(c):
            trail_arr[i] = pt
        elif c > pt:
            trail_arr[i] = max(pt, c - nl)
        elif c < pt:
            trail_arr[i] = min(pt, c + nl)
        else:
            trail_arr[i] = pt

    trail = pd.Series(trail_arr, index=close.index)

    # Crossover signals
    above   = close > trail
    prev_ab = above.shift(1).fillna(False).astype(bool)
    buy     = above & ~prev_ab    # crossed above => BUY
    sell    = ~above & prev_ab   # crossed below => SELL

    return pd.DataFrame({
        "trail":    trail,
        "ut_buy":   buy,
        "ut_sell":  sell,
        "ut_above": above,
    })



# ─── Stock Universe ────────────────────────────────────────────────────────────

# ── Nasdaq-100 static list (full current members) ───────────────────────────
NASDAQ100_STATIC = [
    "AAPL","MSFT","NVDA","AMZN","GOOGL","GOOG","META","TSLA","AVGO","COST",
    "NFLX","AMD","QCOM","CSCO","INTU","AMGN","CMCSA","TXN","ISRG","HON",
    "SBUX","BKNG","PANW","MDLZ","GILD","LRCX","REGN","ADI","VRTX","MCHP",
    "KLAC","CDNS","SNPS","CRWD","FTNT","MELI","ABNB","ORLY","CTAS","DXCM",
    "MAR","WDAY","PCAR","MNST","CEG","MRNA","KHC","PAYX","FAST","ODFL",
    "BKR","VRSK","EXC","FANG","AEP","BIIB","ON","ZS","ANSS","TEAM",
    "PYPL","ADBE","TTWO","IDXX","NXPI","MRVL","DDOG","LULU","CHTR","DLTR",
    "PDD","ARM","SMCI","MU","ROST","ILMN","AXON","DASH","FICO","GFS",
    "GEHC","ROP","SIRI","CPRT","CSGP","TTD","FSLR","ENPH","SPLK","OKTA",
    "ZM","ALGN","WBD","LCID","RIVN","PINS","SNAP","UBER","COIN","PLTR",
    "APP",
]

# ── Static fallback universe (S&P 500 + major NASDAQ) ──────────────────────
STATIC_UNIVERSE = [
    # Mega-caps / widely traded
    "AAPL","MSFT","NVDA","AMZN","GOOGL","GOOG","META","TSLA","AVGO","BRK-B",
    "JPM","LLY","XOM","V","UNH","MA","COST","HD","PG","ORCL",
    "JNJ","ABBV","BAC","NFLX","CRM","CVX","AMD","WMT","KO","PEP",
    "MRK","ACN","CSCO","DIS","ABT","ADBE","MCD","GS","LIN","CAT",
    "DHR","WFC","MS","BX","VZ","INTU","AXP","PFE","AMGN","RTX",
    "IBM","SPGI","GE","HON","ISRG","UBER","CMCSA","T","TXN","LOW",
    "PM","NOW","QCOM","BKNG","ANET","NEE","UNP","SYK","ETN","PLD",
    "BLK","COP","DE","SCHW","MDT","ADP","PANW","TJX","CI","GILD",
    "ELV","VRTX","SBUX","MMC","BSX","SO","REGN","CVS","MO","ICE",
    "AON","CME","ZTS","FI","HCA","DUK","NSC","USB","TGT","PNC",
    "ITW","WM","EMR","GD","MCO","EQIX","APD","FCX","TFC","MMM",
    "SHW","PH","AIG","ADI","LRCX","KLAC","MPC","CTAS","EOG","MSI",
    "PSA","OXY","WELL","HLT","MRNA","AZO","EW","MAR","AFL","ALL",
    "SPG","PCAR","ROST","PAYX","FAST","KMB","GWW","ODFL","HES","CTVA",
    "PRU","BDX","ROP","A","IDXX","EA","FTNT","DXCM","VRSK","MNST",
    "XEL","MTD","EFX","IQV","PCG","GEHC","KEYS","OTIS","CBRE","GLW",
    "APTV","BIIB","DLR","FANG","ALNY","MCHP","NDAQ","ANSS","FDS","TTWO",
    "ZBRA","POOL","WAT","EXPD","CINF","TDY","LDOS","SWKS","CE","DRI",
    "CCL","RCL","MGM","WYNN","LVS","CZR","DKNG","PENN","CHWY","ETSY",
    "PINS","SNAP","RBLX","U","HOOD","COIN","MSTR","RIOT","MARA","CLSK",
    # Additional S&P 500 & NASDAQ
    "AMAT","INTC","MU","ON","STX","WDC","HPQ","DELL","HPE","CDW",
    "FFIV","JNPR","NTAP","AKAM","GDDY","NET","ZS","CRWD","S","OKTA",
    "DDOG","SNOW","MDB","PLTR","PATH","AI","CFLT","GTLB","HUBS","WDAY",
    "VEEV","TEAM","DOCN","TWLO","ZM","RNG","FIVN","NICE","PAYC","PCTY",
    "SMAR","APPF","COUP","NEWR","ESTC","SUMO","ASAN","BILL","AVLR","ALRM",
    "KR","SYY","MDLZ","GIS","K","CAG","CPB","HRL","SJM","MKC",
    "CLX","CL","CHD","EL","COTY","REV","NKE","UAA","RL","PVH",
    "VFC","HBI","GH","LULU","DECK","ONON","SKX","CROX","TPR","CPRI",
    "BA","LMT","NOC","LHX","HII","TXT","KTOS","HWM","CW","ESLT",
    "XOM","CVX","COP","EOG","DVN","MRO","APA","OVV","HAL","SLB",
    "BKR","FTI","NRG","VST","CEG","EXC","AEE","ES","AES","ETR",
    "PEG","EIX","SRE","D","CNP","CMS","LNT","POR","NI","WEC",
    "AWK","WTRG","CWT","MSEX","SJW","ARTNA","YORW","UTMD","RMD","HOLX",
    "VAR","TFX","XRAY","PDCO","HSIC","ALGN","NVST","DNEX","TMDX","AXNX",
    "RXRX","TWST","CDNA","SRPT","BLUE","RARE","SAGE","RCKT","BEAM","EDIT",
    "NTLA","CRSP","FATE","ALLO","KYMR","IMVT","PRCT","SWTX","ACAD","PTCT",
    "ROIV","ARWR","IONS","DNASE","PBYI","OGN","JAZZ","HALO","HRMY","RYTM",
    "FDX","UPS","DAL","UAL","AAL","LUV","ALK","JBLU","SAVE","HA",
    "CSX","KSU","CP","CNI","JBHT","CHRW","EXPD","XPO","SAIA","ODFL",
    "ZTO","GXO","FWRD","MRTN","HTLD","WERN","USX","ARCB","ECHO","LSTR",
]


def get_sp500_tickers() -> list:
    """Fetch S&P 500 tickers from Wikipedia (with browser UA). Returns [] on any failure."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        resp = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers=headers, timeout=15
        )
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        tickers = tables[0]["Symbol"].tolist()
        tickers = [str(t).replace(".", "-") for t in tickers if str(t).isascii()]
        print(f"  -> S&P500: {len(tickers)} tickers from Wikipedia")
        return tickers
    except Exception:
        print("[WARN] Wikipedia S&P500 fetch failed -> using static universe")
        return []


def get_nasdaq100_tickers() -> list:
    """Fetch NASDAQ-100 tickers from Wikipedia. Returns [] on any failure."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        resp = requests.get(
            "https://en.wikipedia.org/wiki/Nasdaq-100",
            headers=headers, timeout=15
        )
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        for t in tables:
            col = "Ticker" if "Ticker" in t.columns else ("Symbol" if "Symbol" in t.columns else None)
            if col:
                tickers = [str(x) for x in t[col].tolist() if str(x).isascii()]
                print(f"  -> NASDAQ100: {len(tickers)} tickers from Wikipedia")
                return tickers
    except Exception:
        print("[WARN] Wikipedia NASDAQ100 fetch failed -> using static universe")
    return []


# ─── Screener Core ─────────────────────────────────────────────────────────────

def screen_ticker(ticker: str, target_date: pd.Timestamp) -> dict | None:
    """
    Download data for ticker, run both indicators, check if both BUY on target_date.
    Returns a dict with result info, or None if no match.
    """
    try:
        # Need 310 days: 200-day SMA warm-up + buffer
        start = (target_date - timedelta(days=310)).strftime("%Y-%m-%d")
        end   = (target_date + timedelta(days=2)).strftime("%Y-%m-%d")

        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df is None or len(df) < 30:
            return None
        df = df.dropna()

        df.index = pd.to_datetime(df.index)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Find the row for target_date
        avail = df[df.index <= target_date]
        if len(avail) == 0:
            return None
        idx = avail.index[-1]

        # ── Condition 1 & 2: LRC Buy + UT Bot Buy ────────────────────────────
        lrc = linear_regression_candles(df, lr_length=11, signal_length=7)
        utb = ut_bot_alerts(df, key_value=2.0, atr_period=1)

        if idx not in lrc.index or idx not in utb.index:
            return None

        lrc_buy = bool(lrc.loc[idx, "lrc_buy"])
        ut_buy  = bool(utb.loc[idx, "ut_buy"])
        if not (lrc_buy and ut_buy):
            return None

        # ── Condition 3: Volume > 10-day average volume ───────────────────────
        vol_series = df["Volume"].astype(float)
        vol_10avg  = vol_series.rolling(10).mean()
        if idx not in vol_10avg.index or pd.isna(vol_10avg.loc[idx]):
            return None
        vol_ok = float(vol_series.loc[idx]) > float(vol_10avg.loc[idx])
        if not vol_ok:
            return None

        # ── Condition 4: Close > 200-day SMA ─────────────────────────────────
        close_series = df["Close"].astype(float)
        ma200        = close_series.rolling(200).mean()
        if idx not in ma200.index or pd.isna(ma200.loc[idx]):
            return None
        ma200_ok = float(close_series.loc[idx]) > float(ma200.loc[idx])
        if not ma200_ok:
            return None

        # ── All 4 conditions met ──────────────────────────────────────────────
        price = float(close_series.loc[idx])
        return {
            "Ticker":      ticker,
            "Date":        idx.strftime("%Y-%m-%d"),
            "Price (USD)": round(price, 2),
            "MA200":       round(float(ma200.loc[idx]), 2),
            "Vol/Avg10":   round(float(vol_series.loc[idx]) / float(vol_10avg.loc[idx]), 2),
            "LRC Buy":     "✓",
            "UT Buy":      "✓",
            "Vol>Avg10":   "✓",
            "MA200 Above": "✓",
        }
    except Exception:
        pass
    return None


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Previous trading day (as of script run time)
    today = pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)
    # Walk back to find the last weekday
    candidate = today - pd.Timedelta(days=1)
    while candidate.weekday() >= 5:  # 5=Sat,6=Sun
        candidate -= pd.Timedelta(days=1)
    target_date = candidate
    print(f"Screening for: {target_date.strftime('%Y-%m-%d')} (previous trading day)\n")

    # Build universe: S&P500 + NASDAQ100 combined + static fallback
    print("Fetching stock universe...")
    sp500  = get_sp500_tickers()
    ndaq   = get_nasdaq100_tickers()
    combined = set(sp500 + ndaq)
    if len(combined) < 50:
        print(f"  -> Dynamic fetch insufficient ({len(combined)} tickers), using static list.")
        combined = combined | set(STATIC_UNIVERSE)
    universe = sorted(combined)
    print(f"Universe size: {len(universe)} tickers\n")

    results = []
    total = len(universe)

    for i, ticker in enumerate(universe, 1):
        print(f"[{i:3d}/{total}] {ticker:<8}", end="  ", flush=True)
        hit = screen_ticker(ticker, target_date)
        if hit:
            results.append(hit)
            print("✓ MATCH")
        else:
            print("–")

    # ── Output ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CONFLUENCE SIGNALS (LRC Buy + UT Bot Buy)")
    print(f"Date: {target_date.strftime('%Y-%m-%d')}")
    print("=" * 60)

    if results:
        result_df = pd.DataFrame(results)
        result_df = result_df.sort_values("Ticker").reset_index(drop=True)
        print(result_df.to_string(index=False))
        # Also save to CSV
        out_path = "screener_results.csv"
        result_df.to_csv(out_path, index=False)
        print(f"\n結果を {out_path} に保存しました。")
    else:
        print("該当銘柄なし（条件を満たすコンフルエンスは見つかりませんでした）")

    return results


if __name__ == "__main__":
    main()
