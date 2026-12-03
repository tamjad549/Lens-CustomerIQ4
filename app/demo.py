import io
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src import features as F
from src.explain import top_reasons
from src.auth import render_authentication, logout

MAX_MB = 150
ORDER = ["Champions", "Loyal", "At Risk", "Lost"]
COLORS = {"Champions": "#2E9E6B", "Loyal": "#3B82F6", "At Risk": "#F59E0B", "Lost": "#E5534B"}
MEANING = {
    "Champions": "Buy often, recently and spend the most. Reward them and keep them happy.",
    "Loyal": "Bought recently and steadily. Keep them engaged with small offers.",
    "At Risk": "Used to buy but have been quiet for months. The best group for win-back offers.",
    "Lost": "Bought rarely and have been gone for a long time. Low priority.",
}

st.set_page_config(page_title="Lens CustomerIQ", layout="wide")


st.markdown(
"""
    <style>

/* KPI cards responsive layout */
@media (max-width: 768px) {
    [data-testid="stHorizontalBlock"]:has(
        [data-testid="stMetric"]
    ) {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 10px !important;
    }

    [data-testid="stHorizontalBlock"]:has(
        [data-testid="stMetric"]
    ) > [data-testid="column"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: unset !important;
    }

    [data-testid="stMetric"] {
        padding: 12px 8px !important;
        min-width: 0 !important;
    }

    [data-testid="stMetricLabel"] {
        font-size: 11px !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 22px !important;
        overflow-wrap: anywhere;
    }
}

    /* Main application background */
    .stApp {
        background-color: #F4F6FA;
        color: #17243A;
    }

    /* Main dashboard layout */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
        width: 100%;
    }

    /* Dark navy sidebar */
    section[data-testid="stSidebar"] {
        background-color: #17243A;
        border-right: 1px solid #263750;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] small {
        color: #E2E8F0;
    }

    /* Sidebar buttons */
    section[data-testid="stSidebar"] button {
        border-radius: 8px;
        border: 1px solid #52627A;
    }

    /* Main headings */
    h1, h2, h3, h4 {
        color: #17243A;
        font-weight: 700;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        padding: 18px;
        border: 1px solid #E5EAF1;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(23, 36, 58, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
    }

    [data-testid="stMetricValue"] {
        color: #17243A;
        font-weight: 700;
    }

    /* Customer segment cards */
    .card {
        border-left: 6px solid var(--c);
        background: #FFFFFF;
        color: #1B2A41;
        padding: 16px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(23, 36, 58, 0.06);
        height: 100%;
        overflow-wrap: anywhere;
    }

    .card h4 {
        margin: 0 0 8px 0;
        color: #17243A;
    }

    .card p {
        margin: 0;
        color: #64748B;
        font-size: 0.9rem;
    }

    /* Upload section */
    [data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px;
    }

    /* Charts */
    [data-testid="stPlotlyChart"] {
        background-color: #FFFFFF;
        border: 1px solid #E8EDF4;
        border-radius: 12px;
        padding: 10px;
        margin-bottom: 12px;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #475569;
    }

    .stTabs [aria-selected="true"] {
        color: #2563EB;
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Responsive improvements */
    @media (max-width: 768px) {
        .block-container {
            padding: 1rem 0.75rem;
        }

        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
            gap: 0.75rem;
        }

        [data-testid="column"] {
            min-width: 100% !important;
            width: 100% !important;
            flex: 1 1 100% !important;
        }

        [data-testid="stMetric"] {
            padding: 12px;
        }

        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            max-width: 100%;
            overflow-x: auto;
        }

        [data-testid="stTabs"] [role="tablist"] {
            overflow-x: auto;
            flex-wrap: nowrap;
        }

        .card {
            margin-bottom: 0.5rem;
        }
    }
    /* Sidebar email and links */
    section[data-testid="stSidebar"] a {
        color: #93C5FD !important;
        font-weight: 500;
    }
    
    /* Sidebar logout button */
    section[data-testid="stSidebar"] button {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px;
        font-weight: 600;
    }
    
    section[data-testid="stSidebar"] button p,
    section[data-testid="stSidebar"] button span {
        color: #FFFFFF !important;
    }
    
    /* Sidebar button hover */
    section[data-testid="stSidebar"] button:hover {
        background-color: #1D4ED8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)




@st.cache_resource
def load_models():
    scaler = joblib.load(ROOT / "models" / "rfm_scaler.joblib")
    km = joblib.load(ROOT / "models" / "kmeans_rfm.joblib")
    model = joblib.load(ROOT / "models" / "churn_xgb.joblib")
    return scaler, km, model


def read_table(file_bytes, filename):
    name = filename.lower()
    try:
        if name.endswith(".csv"):
            return pd.read_csv(io.BytesIO(file_bytes))
        if name.endswith(".xlsx") or name.endswith(".xls"):
            sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
            return pd.concat(sheets.values(), ignore_index=True)
    except Exception:
        pass
    raise ValueError("Could not read this file. Please upload a valid CSV or Excel file.")


@st.cache_data(ttl=1800, max_entries=3, show_spinner="Analysing customers...")
def analyse(file_bytes, filename):
    raw = read_table(file_bytes, filename)
    clean = F.clean_transactions(raw)
    if len(clean) == 0:
        raise ValueError("No usable rows were found after cleaning. Please check the file.")
    feat = F.build_features(clean)
    scaler, km, model = load_models()
    result = F.predict_churn(F.assign_segments(feat, scaler, km), model)
    return result, len(raw), len(clean)


# ---- Authentication Protection ----
if not render_authentication():
    st.stop()

# ---- User Account ----
with st.sidebar:
    st.caption(
        f"Logged in as: {st.session_state['auth_user']['email']}"
    )
    if st.button("Logout", use_container_width=True):
        logout()
        st.rerun()

# ---- Main Dashboard ----
st.title("Lens CustomerIQ")
st.caption("Find your best customers, and the ones who are about to stop buying.")

with st.expander("How does this work?"):
    st.markdown(
        "1. Upload your sales history (a CSV or Excel file).\n"
        "2. The app cleans the data and describes every customer by how recently, "
        "how often and how much they buy.\n"
        "3. Customers are grouped into four segments, and a model estimates the chance "
        "that each customer buys nothing in the next 90 days.\n"
        "4. You get a call list of customers worth contacting, with the reasons."
    )

uploaded = st.file_uploader("Upload your sales history (CSV or Excel)", type=["csv", "xlsx", "xls"])
if uploaded is None:
    st.info("Upload a CSV or Excel file with these columns: " + ", ".join(F.REQUIRED_COLUMNS))
    st.stop()

is_excel = uploaded.name.lower().endswith((".xlsx", ".xls"))
limit_mb = 100 if is_excel else MAX_MB
if uploaded.size > limit_mb * 1024 * 1024:
    hint = " (use CSV for bigger files)" if is_excel else ""
    st.error(f"File is too large. Please upload a file under {limit_mb} MB{hint}.")
    st.stop()

try:
    result, n_raw, n_clean = analyse(uploaded.getvalue(), uploaded.name)
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception:
    st.error("Could not read this file. Please check that it is a valid sales file.")
    st.stop()

if len(result) == 0:
    st.error("No usable rows were found after cleaning. Please check the file.")
    st.stop()

result = result.copy()
result["Risk %"] = (result["ChurnRisk"] * 100).round(1)
_, _, model = load_models()

# ---- Key numbers ----
high = result[result["ChurnRisk"] >= 0.7]
worth = high[high["Segment"] != "Lost"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(result):,}")
k2.metric("High risk (70%+)", f"{len(high):,}")
k3.metric("Worth calling (high risk, not Lost)", f"{len(worth):,}")
k4.metric("Past spend of those customers", f"{worth['Monetary'].sum():,.0f}")
st.caption(f"{n_clean:,} of {n_raw:,} rows were used after cleaning.")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Segments", "Call list", "Customer lookup"])

# ---- Overview ----
with tab1:
    left, right = st.columns(2)
    counts = pd.DataFrame({
        "Segment": ORDER,
        "Customers": [int((result["Segment"] == s).sum()) for s in ORDER],
    })
    fig1 = px.pie(counts, names="Segment", values="Customers", hole=0.55,
                  color="Segment", color_discrete_map=COLORS,
                  category_orders={"Segment": ORDER})
    
    fig1.update_layout(
    title="Customers by segment",
    margin=dict(t=50, b=55, l=10, r=10),
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.15,
        xanchor="center",
        x=0.5,
        font=dict(size=10)
    )
)
    left.plotly_chart(
    fig1,
    width="stretch",
    config={"responsive": True}
)

    avg = pd.DataFrame({
        "Segment": ORDER,
        "Average churn risk %": [
            round(float(result.loc[result["Segment"] == s, "Risk %"].mean()), 1)
            if (result["Segment"] == s).any() else 0.0
            for s in ORDER
        ],
    })
    fig2 = px.bar(avg, x="Segment", y="Average churn risk %", color="Segment",
                  color_discrete_map=COLORS, category_orders={"Segment": ORDER})
    fig2.update_layout(title="Average churn risk by segment", showlegend=False,
                       yaxis_range=[0, 100], margin=dict(t=50, b=10, l=10, r=10))
    right.plotly_chart(
    fig2,
    width="stretch",
    config={"responsive": True}
)
    fig3 = px.histogram(result, x="Risk %", nbins=20, color_discrete_sequence=["#1F6FEB"])
    fig3.update_layout(title="How risky are my customers?", xaxis_title="Churn risk %",
                       yaxis_title="Customers", bargap=0.05,
                       margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(
    fig3,
    width="stretch",
    config={"responsive": True}
)

# ---- Segments ----
with tab2:
    cols = st.columns(4)
    for col, s in zip(cols, ORDER):
        col.markdown(
            f'<div class="card" style="--c:{COLORS[s]}"><h4>{s}</h4><p>{MEANING[s]}</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    profile = result.groupby("Segment").agg(
        Customers=("Customer ID", "count"),
        Recency=("Recency", "median"),
        Frequency=("Frequency", "median"),
        Monetary=("Monetary", "median"),
        Risk=("Risk %", "mean"),
    ).reindex(ORDER).round(1)
    profile.insert(1, "Share %", (profile["Customers"] / len(result) * 100).round(1))
    profile = profile.rename(columns={
        "Recency": "Median recency (days)",
        "Frequency": "Median orders",
        "Monetary": "Median spend",
        "Risk": "Average churn risk %",
    })
    profile.index.name = "Segment"
    st.dataframe(profile)

# ---- Call list ----
with tab3:
    c1, c2, c3 = st.columns(3)
    segs = c1.multiselect("Segments", ORDER, default=["Champions", "Loyal", "At Risk"])
    threshold = c2.slider("Minimum churn risk %", 0, 100, 70, 5)
    sort_by = c3.selectbox("Sort by", ["Churn risk", "Past spend (money at stake)"])

    calls = result[result["Segment"].isin(segs) & (result["ChurnRisk"] >= threshold / 100)]
    sort_col = "Risk %" if sort_by == "Churn risk" else "Monetary"
    calls = calls.sort_values(sort_col, ascending=False).copy()
    if len(calls) > 0:
        calls["Main reasons"] = top_reasons(model, calls, result)
    else:
        calls["Main reasons"] = []

    show = calls[["Customer ID", "Segment", "Risk %", "Main reasons",
                  "Recency", "Frequency", "Monetary"]].rename(columns={"Risk %": "Churn risk %"})
    st.write(f"{len(show):,} customers match")
    st.dataframe(
        show,
        hide_index=True,
        column_config={
            "Churn risk %": st.column_config.ProgressColumn(
                "Churn risk %", min_value=0, max_value=100, format="%.1f"),
        },
    )
    d1, d2 = st.columns(2)
    d1.download_button("Download call list (CSV)", show.to_csv(index=False),
                       file_name="call_list.csv", mime="text/csv")
    xl = io.BytesIO()
    show.to_excel(xl, index=False)
    d2.download_button("Download call list (Excel)", xl.getvalue(), file_name="call_list.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ---- Customer lookup ----
with tab4:
    cid = st.selectbox("Choose a Customer ID", sorted(result["Customer ID"].tolist()))
    row = result[result["Customer ID"] == cid].iloc[[0]]
    reasons = top_reasons(model, row, result)[0]
    r = row.iloc[0]
    a, b, c = st.columns(3)
    a.metric("Churn risk", f"{r['Risk %']:.1f}%")
    b.metric("Segment", str(r["Segment"]))
    c.metric("Past spend", f"{r['Monetary']:,.0f}")
    st.write("Main reasons: " + reasons)
    st.dataframe(row[F.CHURN_FEATURES], hide_index=True)

st.caption("A churn risk is an estimate, not a certainty. The model was trained on the public "
           "Online Retail II data.")