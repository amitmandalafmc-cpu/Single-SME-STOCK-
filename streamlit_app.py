
import io, requests, re
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NSE SME Stock Scanner Fixed", page_icon="📊", layout="wide")
st.title("📊 NSE SME Single Stock Full Volume Scanner — Fixed")
st.caption("ST + SM series support • new SME listings support • clearer symbol validation")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

def nse_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get("https://www.nseindia.com/", timeout=15)
    except Exception:
        pass
    return s

def clean_num(s):
    return pd.to_numeric(
        s.astype(str)
         .str.replace(",", "", regex=False)
         .str.replace("-", "", regex=False)
         .str.replace("%", "", regex=False),
        errors="coerce"
    )

def normalize(df):
    x = df.copy()
    x.columns = [str(c).strip() for c in x.columns]
    aliases = {
        "SYMBOL":"symbol","Symbol":"symbol","symbol":"symbol",
        "SERIES":"series","Series":"series","series":"series",
        "DATE":"date","Date":"date","TIMESTAMP":"date","DATE1":"date",
        "OPEN":"open","Open":"open","OPEN_PRICE":"open",
        "HIGH":"high","High":"high","HIGH_PRICE":"high",
        "LOW":"low","Low":"low","LOW_PRICE":"low",
        "CLOSE":"close","Close":"close","CLOSE_PRICE":"close",
        "PREV_CLOSE":"prev_close","PREV. CLOSE":"prev_close",
        "VOLUME":"volume","Volume":"volume","TOTTRDQTY":"volume","TTL_TRD_QNTY":"volume",
        "VALUE":"value_cr","Value":"value_cr","VALUE (₹ Crores)":"value_cr",
        "TURNOVER_LACS":"turnover_lacs","TOTTRDVAL":"value",
        "NO_OF_TRADES":"trades","TOTALTRADES":"trades","Number of Trades":"trades",
        "DELIV_QTY":"delivery","DELIV_PER":"delivery_pct",
    }
    x = x.rename(columns={c: aliases.get(c,c) for c in x.columns})
    for c in ["open","high","low","close","prev_close","volume","value_cr",
              "turnover_lacs","value","trades","delivery","delivery_pct"]:
        if c in x.columns:
            x[c] = clean_num(x[c])

    if "turnover_lacs" in x.columns and "value_cr" not in x.columns:
        x["value_cr"] = x["turnover_lacs"] / 100.0
    if "value" in x.columns and "value_cr" not in x.columns:
        x["value_cr"] = x["value"] / 1e7

    if "symbol" in x.columns:
        x["symbol"] = x["symbol"].astype(str).str.strip().str.upper()
    if "series" in x.columns:
        x["series"] = x["series"].astype(str).str.strip().str.upper()
    return x

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_sme_universe():
    s = nse_session()
    page = s.get("https://www.nseindia.com/static/market-data/securities-available-for-trading", timeout=20)
    page.raise_for_status()

    links = re.findall(r'href=["\']([^"\']+\.csv[^"\']*)["\']', page.text, flags=re.I)
    sme_links = [u for u in links if "sme" in u.lower()]
    if not sme_links:
        return pd.DataFrame()

    url = sme_links[0]
    if url.startswith("/"):
        url = "https://www.nseindia.com" + url
    elif not url.startswith("http"):
        url = "https://www.nseindia.com/" + url.lstrip("/")

    r = s.get(url, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    x = normalize(df)

    if "symbol" not in x.columns:
        for c in df.columns:
            if "symbol" in str(c).lower():
                x = x.rename(columns={c:"symbol"})
                x["symbol"] = x["symbol"].astype(str).str.strip().str.upper()
                break
    return x

def sme_report_urls(d):
    # Try multiple known archive patterns because NSE report naming can vary.
    ds = d.strftime("%d%m%Y")
    ymd = d.strftime("%Y%m%d")
    return [
        f"https://nsearchives.nseindia.com/content/equities/sme{ds}.csv",
        f"https://nsearchives.nseindia.com/content/equities/SME{ds}.csv",
        f"https://nsearchives.nseindia.com/content/equities/sme_bhavcopy_{ds}.csv",
        f"https://nsearchives.nseindia.com/content/equities/sme_{ymd}.csv",
    ]

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sme_day(date_iso):
    d = datetime.strptime(date_iso, "%Y-%m-%d").date()
    s = nse_session()

    for url in sme_report_urls(d):
        try:
            r = s.get(url, timeout=20)
            if not r.ok or len(r.content) < 50:
                continue
            text = r.content[:200].decode("utf-8", errors="ignore")
            if "<html" in text.lower():
                continue
            df = pd.read_csv(io.BytesIO(r.content))
            x = normalize(df)
            if "symbol" in x.columns and not x.empty:
                x["date"] = pd.Timestamp(d)
                return x
        except Exception:
            continue
    return pd.DataFrame()

def date_candidates(max_days=320):
    d = datetime.now().date()
    for _ in range(max_days):
        if d.weekday() < 5:
            yield d
        d -= timedelta(days=1)

def load_stock(symbol, trading_days=100):
    frames = []
    series_seen = set()
    bar = st.progress(0, text="SME historical data fetch हो रहा है…")

    for d in date_candidates(max(320, trading_days*5)):
        x = fetch_sme_day(d.isoformat())
        if x.empty or "symbol" not in x.columns:
            continue

        row = x[x["symbol"].eq(symbol)].copy()
        if row.empty:
            continue

        # IMPORTANT FIX:
        # Do NOT force EQ series. Keep SME series such as ST and SM.
        if "series" in row.columns:
            series_seen.update(row["series"].dropna().astype(str).tolist())

        frames.append(row)
        bar.progress(min(len(frames)/trading_days,1.0),
                     text=f"{len(frames)} / {trading_days} trading days")

        if len(frames) >= trading_days:
            break

    bar.empty()

    if not frames:
        return pd.DataFrame(), []

    h = pd.concat(frames, ignore_index=True)
    keep = [c for c in [
        "date","symbol","series","open","high","low","close","prev_close",
        "volume","value_cr","trades","delivery","delivery_pct"
    ] if c in h.columns]

    h = h[keep].drop_duplicates(["date","symbol"]).sort_values(
        "date", ascending=False
    ).reset_index(drop=True)

    return h, sorted(series_seen)

def prior_avg(s, i, w=20):
    vals = s.iloc[i+1:i+1+w].dropna()
    return vals.mean() if len(vals) >= 5 else np.nan

def enrich(h):
    h = h.copy()

    if "value_cr" not in h.columns:
        h["value_cr"] = np.nan

    h["1D%"]  = h["close"] / h["close"].shift(-1) - 1
    h["5D%"]  = h["close"] / h["close"].shift(-5) - 1
    h["22D%"] = h["close"] / h["close"].shift(-22) - 1
    h["66D%"] = h["close"] / h["close"].shift(-66) - 1

    h["20D Avg Volume"] = [prior_avg(h["volume"], i) for i in range(len(h))]
    h["Volume Surge (X)"] = h["volume"] / h["20D Avg Volume"]

    h["20D Avg Value (Cr)"] = [prior_avg(h["value_cr"], i) for i in range(len(h))]
    h["Amount Surge (X)"] = h["value_cr"] / h["20D Avg Value (Cr)"]

    if "trades" in h.columns:
        h["20D Avg Trades"] = [prior_avg(h["trades"], i) for i in range(len(h))]
        h["Trade Surge (X)"] = h["trades"] / h["20D Avg Trades"]
    else:
        h["trades"] = np.nan
        h["Trade Surge (X)"] = np.nan

    if "delivery" in h.columns:
        h["20D Avg Delivery"] = [prior_avg(h["delivery"], i) for i in range(len(h))]
        h["Delivery Surge (X)"] = h["delivery"] / h["20D Avg Delivery"]
    else:
        h["delivery"] = np.nan
        h["delivery_pct"] = np.nan
        h["Delivery Surge (X)"] = np.nan

    h["Close Position %"] = np.where(
        (h["high"] - h["low"]) != 0,
        (h["close"] - h["low"]) / (h["high"] - h["low"]),
        np.nan
    )

    h["Avg Traded Price"] = np.where(
        h["volume"] > 0,
        h["value_cr"] * 1e7 / h["volume"],
        np.nan
    )

    h["Score"] = (
        h["Volume Surge (X)"].ge(2).astype(int) * 20 +
        h["Amount Surge (X)"].ge(2).astype(int) * 20 +
        h["Trade Surge (X)"].ge(1.5).astype(int) * 10 +
        h["Delivery Surge (X)"].ge(2).astype(int) * 20 +
        h["delivery_pct"].ge(40).astype(int) * 10 +
        h["1D%"].gt(0).astype(int) * 5 +
        h["5D%"].gt(0).astype(int) * 5 +
        h["22D%"].gt(0).astype(int) * 5 +
        h["Close Position %"].ge(.60).astype(int) * 5
    )

    h["Signal"] = np.select(
        [h["Score"] >= 80, h["Score"] >= 65, h["Score"] >= 50],
        ["VERY STRONG SME","STRONG SME","WATCHLIST"],
        default="NORMAL"
    )
    return h

with st.sidebar:
    st.header("Scanner Settings")
    days = st.select_slider(
        "History",
        options=[40,60,75,90,100,120,150],
        value=100
    )
    st.info("New listing होने पर जितने trading days available हैं, उतने ही दिखेंगे.")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

c1, c2 = st.columns([3,1])
symbol = c1.text_input(
    "NSE SME Symbol",
    value="ADISOFT",
    placeholder="Example: ADISOFT"
).strip().upper()

analyze = c2.button("Analyze", type="primary", use_container_width=True)

if analyze:
    if not symbol:
        st.warning("पहले NSE SME symbol डालें.")
        st.stop()

    # Validate against current SME universe when possible.
    universe_status = "UNKNOWN"
    try:
        u = fetch_sme_universe()
        if not u.empty and "symbol" in u.columns:
            universe_status = "CURRENT SME" if symbol in set(u["symbol"]) else "NOT IN CURRENT SME LIST"
    except Exception:
        pass

    with st.spinner(f"{symbol} का SME data scan हो रहा है…"):
        h, series_seen = load_stock(symbol, days)

    if h.empty:
        if universe_status == "CURRENT SME":
            st.error(
                f"{symbol} current SME list में मिला, लेकिन historical SME report से rows नहीं मिलीं. "
                "यह NSE report-format/availability issue हो सकता है."
            )
        elif universe_status == "NOT IN CURRENT SME LIST":
            st.error(
                f"{symbol} current SME list में नहीं मिला और SME historical report में भी नहीं मिला. "
                "Symbol spelling check करें या stock main board पर migrate हो चुका हो सकता है."
            )
        else:
            st.error("SME historical data नहीं मिला. Symbol check करें और Refresh करके फिर try करें.")
        st.stop()

    e = enrich(h)
    x = e.iloc[0]

    st.success(
        f"Symbol: {symbol} | Status: {universe_status} | "
        f"Series detected: {', '.join(series_seen) if series_seen else 'NA'} | "
        f"Available rows: {len(e)}"
    )

    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("Close", f"₹{x['close']:,.2f}")
    m2.metric("Traded Value", f"₹{x['value_cr']:.2f} Cr" if pd.notna(x["value_cr"]) else "NA")
    m3.metric("Volume Surge", f"{x['Volume Surge (X)']:.2f}X" if pd.notna(x["Volume Surge (X)"]) else "NA")
    m4.metric("Delivery Surge", f"{x['Delivery Surge (X)']:.2f}X" if pd.notna(x["Delivery Surge (X)"]) else "NA")
    m5.metric("Score", f"{int(x['Score'])}/100")

    st.subheader("Latest Snapshot")
    snapshot = pd.DataFrame({
        "Metric": [
            "Date","Series","Open","High","Low","Close","1D %","5D %","22D %","66D %",
            "Traded Value (Cr)","Volume","20D Avg Volume","Volume Surge (X)",
            "Trades","Trade Surge (X)","Delivery Qty","Delivery %","Delivery Surge (X)",
            "Avg Traded Price","Close Position %","Score","Signal"
        ],
        "Value": [
            x["date"].strftime("%d-%b-%Y"),
            x.get("series",""),
            x["open"],x["high"],x["low"],x["close"],
            x["1D%"],x["5D%"],x["22D%"],x["66D%"],
            x["value_cr"],x["volume"],x["20D Avg Volume"],x["Volume Surge (X)"],
            x.get("trades",np.nan),x.get("Trade Surge (X)",np.nan),
            x.get("delivery",np.nan),x.get("delivery_pct",np.nan),
            x.get("Delivery Surge (X)",np.nan),x["Avg Traded Price"],
            x["Close Position %"],x["Score"],x["Signal"]
        ]
    })
    st.dataframe(snapshot, use_container_width=True, hide_index=True)

    st.subheader("Historical Data — Same Format")
    cols = [
        "date","series","value_cr","open","high","low","close",
        "1D%","5D%","22D%","66D%","volume","20D Avg Volume","Volume Surge (X)",
        "trades","Trade Surge (X)","delivery","delivery_pct","Delivery Surge (X)",
        "Avg Traded Price","Close Position %","Score","Signal"
    ]
    cols = [c for c in cols if c in e.columns]
    view = e[cols].copy().rename(columns={
        "date":"Date","series":"Series","value_cr":"Traded Value (Cr)",
        "open":"Open","high":"High","low":"Low","close":"Close",
        "volume":"Volume","trades":"Trades","delivery":"Delivery Qty",
        "delivery_pct":"Delivery %"
    })
    st.dataframe(view, use_container_width=True, hide_index=True, height=650)

    st.subheader("Charts")
    chart = e.sort_values("date").set_index("date")
    st.line_chart(chart[["close"]].rename(columns={"close":"Close"}), height=280)
    st.bar_chart(chart[["volume"]].rename(columns={"volume":"Volume"}), height=280)
    if "delivery" in chart.columns and chart["delivery"].notna().any():
        st.bar_chart(chart[["delivery"]].rename(columns={"delivery":"Delivery Qty"}), height=280)

    st.download_button(
        "⬇️ Download Full SME Analysis CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name=f"{symbol}_SME_Full_Volume_Analysis.csv",
        mime="text/csv"
    )

st.divider()
st.markdown("""
### Fixes in this version
- **ST series supported**
- **SM series supported**
- SME rows are **not filtered as EQ**
- New listings with fewer than 66 sessions are handled; longer-period columns may stay blank until enough history exists
- Current SME-list validation added
- Clearer error messages distinguish **symbol issue** from **NSE report issue**
""")

st.warning("Delivery Qty/Delivery % और Trades finalized EOD fields हैं; true intraday-live delivery नहीं है.")
st.caption("Research tool only. Not investment advice. NSE public report URLs can change or rate-limit cloud servers.")
