
import io, requests
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NSE Single SME Stock Scanner", page_icon="📊", layout="wide")
st.title("📊 NSE Single SME Stock Full Volume Scanner")
st.caption("एक SME stock का पूरा volume, traded value, trades, delivery और momentum analysis")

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
        s.astype(str).str.replace(",", "", regex=False)
         .str.replace("-", "", regex=False)
         .str.replace("%", "", regex=False),
        errors="coerce"
    )

def normalize(df):
    x = df.copy()
    x.columns = [str(c).strip() for c in x.columns]
    aliases = {
        "SYMBOL":"symbol","Symbol":"symbol","symbol":"symbol",
        "SERIES":"series","Series":"series",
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
    for c in ["open","high","low","close","prev_close","volume","value_cr","turnover_lacs",
              "value","trades","delivery","delivery_pct"]:
        if c in x.columns:
            x[c] = clean_num(x[c])
    if "turnover_lacs" in x.columns and "value_cr" not in x.columns:
        x["value_cr"] = x["turnover_lacs"] / 100.0
    if "value" in x.columns and "value_cr" not in x.columns:
        x["value_cr"] = x["value"] / 1e7
    return x

def sme_report_url(d):
    return f"https://nsearchives.nseindia.com/content/equities/sme{d.strftime('%d%m%Y')}.csv"

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_day(date_iso):
    d = datetime.strptime(date_iso, "%Y-%m-%d").date()
    s = nse_session()
    r = s.get(sme_report_url(d), timeout=20)
    if not r.ok:
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.BytesIO(r.content))
    except Exception:
        return pd.DataFrame()
    x = normalize(df)
    if "symbol" in x.columns:
        x["symbol"] = x["symbol"].astype(str).str.strip().str.upper()
    x["date"] = pd.Timestamp(d)
    return x

def date_candidates(max_days=260):
    d = datetime.now().date()
    for _ in range(max_days):
        if d.weekday() < 5:
            yield d
        d -= timedelta(days=1)

def load_stock(symbol, trading_days=100):
    frames=[]
    bar=st.progress(0, text="SME historical data fetch हो रहा है…")
    for d in date_candidates(max(260, trading_days*4)):
        x = fetch_day(d.isoformat())
        if x.empty or "symbol" not in x.columns:
            continue
        row = x[x["symbol"].eq(symbol.upper())].copy()
        if row.empty:
            continue
        frames.append(row)
        bar.progress(min(len(frames)/trading_days,1.0),
                     text=f"{len(frames)} / {trading_days} trading days")
        if len(frames) >= trading_days:
            break
    bar.empty()
    if not frames:
        return pd.DataFrame()
    h = pd.concat(frames, ignore_index=True)
    keep = [c for c in ["date","symbol","series","open","high","low","close","prev_close",
                         "volume","value_cr","trades","delivery","delivery_pct"] if c in h.columns]
    return h[keep].drop_duplicates(["date","symbol"]).sort_values("date", ascending=False).reset_index(drop=True)

def prior_avg(s,i,w=20):
    vals = s.iloc[i+1:i+1+w].dropna()
    return vals.mean() if len(vals)>=5 else np.nan

def enrich(h):
    h=h.copy()
    if "value_cr" not in h.columns:
        h["value_cr"]=np.nan

    h["1D%"] = h["close"]/h["close"].shift(-1)-1
    h["5D%"] = h["close"]/h["close"].shift(-5)-1
    h["22D%"] = h["close"]/h["close"].shift(-22)-1
    h["66D%"] = h["close"]/h["close"].shift(-66)-1

    h["20D Avg Volume"]=[prior_avg(h["volume"],i) for i in range(len(h))]
    h["Volume Surge (X)"]=h["volume"]/h["20D Avg Volume"]

    h["20D Avg Value (Cr)"]=[prior_avg(h["value_cr"],i) for i in range(len(h))]
    h["Amount Surge (X)"]=h["value_cr"]/h["20D Avg Value (Cr)"]

    if "trades" in h.columns:
        h["20D Avg Trades"]=[prior_avg(h["trades"],i) for i in range(len(h))]
        h["Trade Surge (X)"]=h["trades"]/h["20D Avg Trades"]
    else:
        h["trades"]=np.nan
        h["Trade Surge (X)"]=np.nan

    if "delivery" in h.columns:
        h["20D Avg Delivery"]=[prior_avg(h["delivery"],i) for i in range(len(h))]
        h["Delivery Surge (X)"]=h["delivery"]/h["20D Avg Delivery"]
    else:
        h["delivery"]=np.nan
        h["delivery_pct"]=np.nan
        h["Delivery Surge (X)"]=np.nan

    h["Close Position %"]=np.where(
        (h["high"]-h["low"])!=0,
        (h["close"]-h["low"])/(h["high"]-h["low"]),
        np.nan
    )
    h["Avg Traded Price"]=np.where(h["volume"]>0, h["value_cr"]*1e7/h["volume"], np.nan)

    h["Score"] = (
        h["Volume Surge (X)"].ge(2).astype(int)*20 +
        h["Amount Surge (X)"].ge(2).astype(int)*20 +
        h["Trade Surge (X)"].ge(1.5).astype(int)*10 +
        h["Delivery Surge (X)"].ge(2).astype(int)*20 +
        h["delivery_pct"].ge(40).astype(int)*10 +
        h["1D%"].gt(0).astype(int)*5 +
        h["5D%"].gt(0).astype(int)*5 +
        h["22D%"].gt(0).astype(int)*5 +
        h["Close Position %"].ge(.60).astype(int)*5
    )
    h["Signal"]=np.select(
        [h["Score"]>=80,h["Score"]>=65,h["Score"]>=50],
        ["VERY STRONG SME","STRONG SME","WATCHLIST"], default="NORMAL"
    )
    return h

with st.sidebar:
    st.header("Scanner Settings")
    days = st.select_slider("History", options=[70,75,90,100,120,150], value=100)
    st.markdown("**SME Strong Setup**")
    st.write("Volume Surge ≥ 2X")
    st.write("Amount Surge ≥ 2X")
    st.write("Trade Surge ≥ 1.5X")
    st.write("Delivery Surge ≥ 2X")
    st.write("Delivery % ≥ 40%")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

c1,c2 = st.columns([3,1])
symbol = c1.text_input("NSE SME Symbol", value="", placeholder="Example: SME stock symbol").strip().upper()
analyze = c2.button("Analyze", type="primary", use_container_width=True)

if analyze:
    if not symbol:
        st.warning("पहले NSE SME symbol डालें.")
        st.stop()

    with st.spinner(f"{symbol} का पूरा SME volume analysis तैयार हो रहा है…"):
        h=load_stock(symbol,days)

    if h.empty:
        st.error("यह symbol SME bhavcopy में नहीं मिला। Symbol check करके फिर try करें.")
        st.stop()

    e=enrich(h)
    x=e.iloc[0]

    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("Close", f"₹{x['close']:,.2f}")
    m2.metric("Traded Value", f"₹{x['value_cr']:.2f} Cr" if pd.notna(x['value_cr']) else "NA")
    m3.metric("Volume Surge", f"{x['Volume Surge (X)']:.2f}X" if pd.notna(x['Volume Surge (X)']) else "NA")
    m4.metric("Delivery Surge", f"{x['Delivery Surge (X)']:.2f}X" if pd.notna(x['Delivery Surge (X)']) else "NA")
    m5.metric("Score", f"{int(x['Score'])}/100")

    st.subheader("Latest Snapshot")
    summary = pd.DataFrame({
        "Metric":[
            "Date","Open","High","Low","Close","1D %","5D %","22D %","66D %",
            "Traded Value (Cr)","Volume","20D Avg Volume","Volume Surge (X)",
            "Trades","Trade Surge (X)","Delivery Qty","Delivery %","Delivery Surge (X)",
            "Avg Traded Price","Close Position %","Score","Signal"
        ],
        "Value":[
            x["date"].strftime("%d-%b-%Y"),x["open"],x["high"],x["low"],x["close"],
            x["1D%"],x["5D%"],x["22D%"],x["66D%"],x["value_cr"],x["volume"],
            x["20D Avg Volume"],x["Volume Surge (X)"],x.get("trades",np.nan),
            x.get("Trade Surge (X)",np.nan),x.get("delivery",np.nan),
            x.get("delivery_pct",np.nan),x.get("Delivery Surge (X)",np.nan),
            x["Avg Traded Price"],x["Close Position %"],x["Score"],x["Signal"]
        ]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Historical Data — Same Format")
    cols=[
        "date","value_cr","open","high","low","close","1D%","5D%","22D%","66D%",
        "volume","20D Avg Volume","Volume Surge (X)","trades","Trade Surge (X)",
        "delivery","delivery_pct","Delivery Surge (X)","Avg Traded Price",
        "Close Position %","Score","Signal"
    ]
    cols=[c for c in cols if c in e.columns]
    view=e[cols].copy().rename(columns={
        "date":"Date","value_cr":"Traded Value (Cr)","open":"Open","high":"High",
        "low":"Low","close":"Close","volume":"Volume","trades":"Trades",
        "delivery":"Delivery Qty","delivery_pct":"Delivery %"
    })
    st.dataframe(view, use_container_width=True, hide_index=True, height=650)

    st.subheader("Charts")
    chart=e.sort_values("date").set_index("date")
    st.line_chart(chart[["close"]].rename(columns={"close":"Close"}), height=280)
    st.bar_chart(chart[["volume"]].rename(columns={"volume":"Volume"}), height=280)
    if "delivery" in chart:
        st.bar_chart(chart[["delivery"]].rename(columns={"delivery":"Delivery Qty"}), height=280)

    st.download_button(
        "⬇️ Download Full SME Analysis CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name=f"{symbol}_SME_Full_Volume_Analysis.csv",
        mime="text/csv"
    )

st.warning("Delivery Qty/Delivery % और Trades finalized EOD fields हैं; true intraday-live delivery नहीं है.")
st.caption("Research tool only. Not investment advice. NSE public report URLs may change or rate-limit cloud servers.")
