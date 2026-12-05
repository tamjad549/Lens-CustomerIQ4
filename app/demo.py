import base64
import html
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
    :root { --navy:#111827; --navy-2:#17243A; --blue:#3B82F6; --purple:#8B5CF6;
            --bg:#F5F7FC; --muted:#64748B; --line:#E4EAF2; }
    .stApp { background:var(--bg); color:var(--navy-2); }
    .block-container { max-width:1320px; padding:2.5rem 2.25rem 3rem; }
    html:has(.about-page) { scroll-padding-top:4rem; }
    .main .block-container:has(.about-page) { padding-top:3.5rem; }
    h1,h2,h3,h4 { color:var(--navy-2); letter-spacing:-.025em; }
    h1 { font-size:2.45rem !important; }
    [data-testid="stCaptionContainer"] { color:var(--muted); }
    section[data-testid="stSidebar"] { background:linear-gradient(180deg,#111827 0%,#17243A 100%); border-right:1px solid #263750; }
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] small { color:#DCE5F2; }
    section[data-testid="stSidebar"] .dpo-logo-frame { background:linear-gradient(135deg,#111827,#253650); border:1px solid #344761; padding:10px; border-radius:14px; }
    section[data-testid="stSidebar"] .dpo-logo-frame img { display:block; width:100%; height:auto; }
    section[data-testid="stSidebar"] button { border-radius:9px; font-weight:600; }
    section[data-testid="stSidebar"] button[kind="secondary"] { background:transparent; border-color:transparent; color:#DCE5F2; }
    section[data-testid="stSidebar"] button[kind="secondary"]:hover { background:#253650; border-color:#344761; color:#fff; }
    section[data-testid="stSidebar"] button[kind="primary"] { background:#6D4AFF; border-color:#8B5CF6; color:#fff; }
    /* Reserve space below Streamlit's top toolbar as each page scrolls. */
    .about-page { height:.75rem; }
    [data-testid="stMetric"] { background:#fff; padding:20px; border:1px solid var(--line); border-radius:15px; box-shadow:0 5px 18px #17243A0A; min-width:0; }
    [data-testid="stMetricLabel"] { color:var(--muted); font-weight:600; }
    [data-testid="stMetricValue"] { color:var(--navy-2); font-weight:750; overflow-wrap:anywhere; }
    [data-testid="stFileUploader"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:14px; }
    [data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:12px; margin-bottom:14px; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { color:#64748B; font-weight:600; padding:12px 15px; }
    .stTabs [aria-selected="true"] { color:#2563EB; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .card { border-top:3px solid var(--c); background:#fff; color:#1B2A41; padding:19px; border-radius:14px; box-shadow:0 5px 18px #17243A0A; height:100%; overflow-wrap:anywhere; }
    .card h4 { margin:0 0 9px; } .card p { margin:0; color:var(--muted); font-size:.92rem; line-height:1.55; }
    .eyebrow { color:#2563EB; font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
    .hero-badge { display:inline-block; padding:7px 11px; border:1px solid #D9E5FF; border-radius:999px; background:#EFF5FF; color:#2859B8; font-size:.82rem; font-weight:650; }
    .brand-note { color:#91A2BB; font-size:.78rem; }
    .settings-profile-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr)); gap:14px; margin:1rem 0 2rem; }
    .settings-profile-card { min-width:0; background:#fff; border:1px solid var(--line); border-radius:14px; padding:18px; box-shadow:0 5px 18px #17243A0A; }
    .settings-profile-top { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px; }
    .settings-profile-label { color:var(--muted); font-size:.84rem; font-weight:650; }
    .settings-readonly { flex:none; color:#6B5BC7; background:#F2EFFF; border:1px solid #E4DCFF; border-radius:999px; padding:4px 8px; font-size:.7rem; font-weight:650; }
    .settings-profile-value { color:var(--navy-2); font-size:1.02rem; font-weight:650; overflow-wrap:anywhere; }
    .settings-security-copy { color:var(--muted); line-height:1.6; margin:.25rem 0 1rem; }
    .st-key-password_reset button { min-height:46px; font-weight:650; border-radius:10px; background:#6D4AFF; border-color:#6D4AFF; }
    .st-key-password_reset button:hover { background:#5B3DE0; border-color:#5B3DE0; }
    @media(max-width:520px) { .settings-profile-grid { grid-template-columns:1fr; gap:10px; } .settings-profile-card { padding:15px; } }
    @media(max-width:850px) { .block-container { padding:1.5rem 1rem 2rem; }
      .main .block-container:has(.about-page) { padding-top:2.5rem; } h1 { font-size:2rem !important; }
      [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) { display:grid !important; grid-template-columns:repeat(2,minmax(0,1fr)) !important; gap:10px !important; }
      [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="column"] { width:100% !important; min-width:0 !important; flex:unset !important; }
      [data-testid="stMetric"] { padding:13px 10px; } [data-testid="stMetricValue"] { font-size:1.35rem; }
      .stTabs [role="tablist"] { overflow-x:auto; flex-wrap:nowrap; } }
    @media(max-width:520px) { .block-container { padding:.9rem .7rem 1.5rem; }
      .main .block-container:has(.about-page) { padding-top:2rem; } h1 { font-size:1.75rem !important; }
      [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) { grid-template-columns:1fr 1fr !important; gap:8px !important; } }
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


# ---- User Account & Sidebar ----
with st.sidebar:

    # DPO Branding
    logo_path = ROOT / "assets" / "assets" / "DIGITAL-PORTAL-OFFICIAL-1.webp"

    if logo_path.exists():
        logo_data = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        st.markdown(
            "<div class='dpo-logo-frame'>"
            f"<img src='data:image/webp;base64,{logo_data}' alt='Digital Portal Official logo'>"
            "</div>",
            unsafe_allow_html=True,
        )
    st.markdown("<div style='padding:8px 4px 14px'><b style='font-size:1.05rem;color:#fff'>Lens CustomerIQ</b><br><small style='color:#9FB0C8'>✦ AI CUSTOMER ANALYTICS</small></div>", unsafe_allow_html=True)

    # Application Navigation
    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "Dashboard"

    nav_items = [
        ("Dashboard", ":material/dashboard:", "nav_dashboard"),
        ("About", ":material/info:", "nav_about"),
        ("Settings", ":material/settings:", "nav_settings"),
    ]
    for page, icon, key in nav_items:
        if st.button(
            page,
            icon=icon,
            use_container_width=True,
            type="primary" if st.session_state["selected_page"] == page else "secondary",
            key=key,
        ):
            st.session_state["selected_page"] = page
            st.rerun()
    selected_page = st.session_state["selected_page"]

    st.markdown("<div style='height:22vh'></div>", unsafe_allow_html=True)

    # User Account
    st.markdown("<div class='brand-note'>SIGNED IN AS</div>", unsafe_allow_html=True)
    st.caption(st.session_state["auth_user"]["email"])

    if st.button("↪  Log out", use_container_width=True, key="sidebar_logout"):
        logout()
        st.rerun()

    st.markdown("<div class='brand-note' style='margin-top:14px'>Powered by Digital Portal Official</div>", unsafe_allow_html=True)

if selected_page == "About":
    st.markdown('<div class="about-page"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">ABOUT THE PLATFORM</div>', unsafe_allow_html=True)
    st.title("Customer intelligence, made actionable")
    st.caption("Lens CustomerIQ turns transaction history into clear customer segments and churn insights.")
    st.markdown("### From sales history to stronger relationships")
    st.write("The platform helps teams understand who their customers are, spot early signs of disengagement, and focus outreach where it can make the biggest difference.")
    a, b, c = st.columns(3)
    a.markdown('<div class="card" style="--c:#3B82F6"><h4>01 · Prepare</h4><p>Upload sales history. The app validates required fields and summarizes customer recency, frequency, and spend.</p></div>', unsafe_allow_html=True)
    b.markdown('<div class="card" style="--c:#8B5CF6"><h4>02 · Understand</h4><p>Existing segmentation and churn models estimate customer groups and the chance of no purchase in the next 90 days.</p></div>', unsafe_allow_html=True)
    c.markdown('<div class="card" style="--c:#10B981"><h4>03 · Act</h4><p>Review the call list, explore explanations, and export selected customers for follow-up.</p></div>', unsafe_allow_html=True)
    st.markdown("### Customer segments")
    segment_cols = st.columns(4)
    segment_icons = {"Champions":"✦", "Loyal":"♡", "At Risk":"◷", "Lost":"○"}
    for col, segment in zip(segment_cols, ORDER):
        col.markdown(f'<div class="card" style="--c:{COLORS[segment]}"><h4>{segment_icons[segment]} &nbsp;{segment}</h4><p>{MEANING[segment]}</p></div>', unsafe_allow_html=True)
    st.markdown("### Built with")
    st.write("Python · Streamlit · Pandas · Plotly · Scikit-learn · XGBoost · Supabase Authentication")
    st.caption("Lens CustomerIQ · Powered by Digital Portal Official")
    st.stop()

if selected_page == "Settings":
    st.markdown('<div class="eyebrow">WORKSPACE PREFERENCES</div>', unsafe_allow_html=True)
    st.title("Settings")
    st.caption("View your profile information and manage account security.")

    st.markdown("### Profile")
    st.caption("Your account details are shown below. These fields are read-only.")
    account_email = st.session_state["auth_user"].get("email", "")
    username = account_email.partition("@")[0] if account_email else "Not available"
    profile_fields = [
        ("Username", username),
        ("Organization", "Digital Portal Official"),
        ("Email address", account_email or "Not available"),
    ]
    cards = []
    for label, value in profile_fields:
        cards.append(
            "<div class='settings-profile-card'>"
            "<div class='settings-profile-top'>"
            f"<span class='settings-profile-label'>{html.escape(label)}</span>"
            "<span class='settings-readonly'>Read-only</span>"
            "</div>"
            f"<div class='settings-profile-value'>{html.escape(str(value))}</div>"
            "</div>"
        )
    st.markdown(
        "<div class='settings-profile-grid'>" + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Security")
    with st.container(border=True):
        st.markdown("#### Password reset")
        st.markdown(
            "<p class='settings-security-copy'>Request a secure reset link for your registered "
            f"email address (<strong>{html.escape(account_email or 'your account email')}</strong>). "
            "If password recovery is enabled, Supabase will process the request and may send a link. "
            "Email delivery is not confirmed by this app.</p>",
            unsafe_allow_html=True,
        )
        if st.button(
            "Request password reset link",
            type="primary",
            icon=":material/lock_reset:",
            use_container_width=True,
            key="password_reset",
        ):
            try:
                from src.auth import get_supabase_client
                get_supabase_client().auth.reset_password_for_email(account_email)
                st.success(
                    "Password reset request submitted. Supabase will handle the request; "
                    "this app cannot confirm whether an email was delivered."
                )
            except Exception:
                st.error(
                    "Unable to submit the password reset request. Please try again later "
                    "or contact your workspace administrator."
                )
    st.stop()

# ---- Main Dashboard ----
st.markdown('<div class="eyebrow">CUSTOMER ANALYTICS</div>', unsafe_allow_html=True)
st.title("Lens CustomerIQ")
st.caption("Understand customer behavior. Predict churn. Grow customer loyalty.")
st.markdown('<span class="hero-badge">✦ &nbsp; AI-powered customer analytics</span>', unsafe_allow_html=True)

with st.expander("How does this work?"):
    st.markdown(
        "1. Upload your sales history (a CSV or Excel file).\n"
        "2. The app cleans the data and describes every customer by how recently, "
        "how often and how much they buy.\n"
        "3. Customers are grouped into four segments, and a model estimates the chance "
        "that each customer buys nothing in the next 90 days.\n"
        "4. You get a call list of customers worth contacting, with the reasons."
    )

st.markdown("### Upload Sales Data")
st.caption("Upload your CSV or Excel sales history to generate customer insights.")
uploaded = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"], label_visibility="collapsed", help="Supported formats: CSV, XLSX, XLS")
st.caption("Supported formats: CSV, XLSX, XLS · Maximum 150 MB for CSV and 100 MB for Excel")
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
k1.metric("♙  Total Customers", f"{len(result):,}")
k2.metric("⚠  High Churn Risk", f"{len(high):,}")
k3.metric("☎  Customers Worth Calling", f"{len(worth):,}")
k4.metric("↗  Revenue at Stake · Past Spend", f"{worth['Monetary'].sum():,.0f}")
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
    paper_bgcolor="white", plot_bgcolor="white",
    font=dict(family="Inter, Arial, sans-serif", color="#17243A", size=12),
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
                       paper_bgcolor="white", plot_bgcolor="white",
                       font=dict(family="Inter, Arial, sans-serif", color="#17243A", size=12),
                       xaxis_title=None,
                       yaxis_range=[0, 100], margin=dict(t=50, b=10, l=10, r=10))
    right.plotly_chart(
    fig2,
    width="stretch",
    config={"responsive": True}
)
    fig3 = px.histogram(result, x="Risk %", nbins=20, color_discrete_sequence=["#1F6FEB"])
    fig3.update_layout(title="Customer churn risk distribution", xaxis_title="Churn risk %",
                       yaxis_title="Customers", bargap=0.05,
                       paper_bgcolor="white", plot_bgcolor="white",
                       font=dict(family="Inter, Arial, sans-serif", color="#17243A", size=12),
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
