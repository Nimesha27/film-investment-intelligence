"""Professional Streamlit interface for the existing Movie Dashboard pipeline."""
import html
import math
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_pipeline import run_pipeline

st.set_page_config(page_title="Film Investment Intelligence", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")

BG = "#0B1120"
PANEL = "#152033"
BORDER = "#29394D"
TEXT = "#F1F5F9"
MUTED = "#A6B4C8"
TEAL = "#2DD4BF"
BLUE = "#60A5FA"
RISK_ORDER = ["Low", "Medium", "High"]
RISK_COLORS = {"Low": "#2DD4BF", "Medium": "#FBBF24", "High": "#FB7185"}
ROI_LABELS = {"roi_conservative": "Conservative", "roi_expected": "Expected", "roi_upside": "Upside"}
ROI_COLORS = {"Conservative": "#94A3B8", "Expected": BLUE, "Upside": TEAL}

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#0B1120;color:#F1F5F9;}
[data-testid="stSidebar"] {background:#111B2C;border-right:1px solid #29394D;}
[data-testid="stHeader"] {background:#0B1120;}
.block-container {max-width:1500px;padding:2rem 2.2rem 3rem;}
[data-testid="stMetric"] {
    background:#152033;border:1px solid #29394D;border-radius:12px;
    padding:16px 18px;min-height:108px;box-sizing:border-box;
}
[data-testid="stMetricLabel"] {color:#A6B4C8;}
[data-testid="stMetricValue"] {color:#F1F5F9;font-size:clamp(1.25rem,2.1vw,2rem);}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:12px;}
[data-testid="stCaptionContainer"] {color:#A6B4C8;}
.brand {font-size:1.2rem;font-weight:750;letter-spacing:-.025em;color:#F1F5F9;}
.brand-accent {color:#2DD4BF;}
.eyebrow {color:#2DD4BF;font-size:.75rem;font-weight:650;letter-spacing:.10em;text-transform:uppercase;}
.page-title {font-size:clamp(1.8rem,3vw,2.55rem);font-weight:750;letter-spacing:-.04em;color:#F1F5F9;line-height:1.15;margin:.25rem 0 .45rem;}
.page-sub {color:#A6B4C8;font-size:1rem;margin-bottom:1.25rem;}
.context {font-size:.82rem;color:#A6B4C8;border-bottom:1px solid #29394D;padding:0 0 .9rem;margin-bottom:1rem;}
@media(max-width:700px){.block-container{padding:1rem .85rem 2rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Preparing film data and model scores...")
def load_dashboard_data():
    return run_pipeline()


def number(value, digits=1):
    try:
        return f"{float(value):,.{digits}f}" if math.isfinite(float(value)) else "—"
    except (TypeError, ValueError):
        return "—"


def money(value):
    try:
        value = float(value)
        if not math.isfinite(value):
            return "—"
    except (TypeError, ValueError):
        return "—"
    sign = "-" if value < 0 else ""
    value = abs(value)
    for unit, div in [("B", 1e9), ("M", 1e6), ("K", 1e3)]:
        if value >= div:
            return f"{sign}${value / div:,.2f}{unit}"
    return f"{sign}${value:,.0f}"


def pct(value):
    try:
        return f"{float(value):.1%}" if math.isfinite(float(value)) else "—"
    except (TypeError, ValueError):
        return "—"


def valid_financials(df):
    return df.loc[df["budget"].gt(0)].copy()


def chart(fig, height=340):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family="Arial, sans-serif", size=12, color=TEXT),
        margin=dict(l=36, r=24, t=22, b=36), height=height,
        legend=dict(title_text="", orientation="h", x=0, y=-0.2),
        hoverlabel=dict(bgcolor="#243249", font_color=TEXT),
    )
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER, automargin=True,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER, automargin=True,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "scrollZoom": False})


def section(title, description=None):
    st.subheader(title)
    if description:
        st.caption(description)


def risk_chart(df):
    counts = df["risk_level"].astype("string").value_counts().reindex(RISK_ORDER, fill_value=0)
    counts = counts[counts.gt(0)]
    if counts.empty:
        st.info("No risk classifications are available.")
        return
    fig = go.Figure(go.Pie(labels=counts.index.tolist(), values=counts.tolist(),
                           hole=.72, sort=False,
                           marker=dict(colors=[RISK_COLORS[x] for x in counts.index],
                                       line=dict(color=PANEL, width=2)),
                           textinfo="percent", hovertemplate="%{label}: %{value:,} films (%{percent})<extra></extra>"))
    fig.add_annotation(x=.5, y=.5, text=f"<b>{int(counts.sum()):,}</b><br>films", showarrow=False,
                       font=dict(size=19, color=TEXT))
    chart(fig, 320)


def trend_chart(df):
    trend = (df.dropna(subset=["release_year", "greenlight_score"])
             .groupby("release_year", as_index=False)
             .agg(score=("greenlight_score", "mean"), films=("greenlight_score", "count"))
             .sort_values("release_year"))
    if trend.empty:
        st.info("No release-year data is available.")
        return
    fig = px.line(trend, x="release_year", y="score", markers=True,
                  labels={"release_year": "Release year", "score": "Mean score", "films": "Films"},
                  hover_data={"films": True, "score": ":.1f", "release_year": ":.0f"})
    fig.update_traces(line=dict(color=TEAL, width=2.6), marker=dict(size=4),
                      fill="tozeroy", fillcolor="rgba(45,212,191,0.07)")
    fig.update_yaxes(range=[0, 105])
    chart(fig, 320)


def roi_chart(df, limit=10):
    top = valid_financials(df).dropna(subset=list(ROI_LABELS)).nlargest(limit, "greenlight_score").copy()
    if top.empty:
        st.info("No films with valid budget and scenario values match these filters.")
        return
    top["film"] = [f"{i+1}. {title}" for i, title in enumerate(top["title"])]
   long = top[["film"] + list(ROI_LABELS)].melt(id_vars="film", value_vars=list(ROI_LABELS), var_name="scenario", value_name="roi")
    long["scenario"] = long["scenario"].map(ROI_LABELS)
    fig = px.bar(long, x="roi", y="film", color="scenario", orientation="h", barmode="group",
                 category_orders={"film": top["film"].tolist(), "scenario": list(ROI_COLORS)},
                 color_discrete_map=ROI_COLORS, labels={"film": "", "roi": "Revenue-to-budget return", "scenario": "Scenario"})
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickformat=".0%")
    fig.update_traces(hovertemplate="%{y}<br>ROI: %{x:.1%}<extra>%{fullData.name}</extra>")
    chart(fig, max(370, 40 * len(top) + 100))


def scatter_chart(df):
    data = valid_financials(df).dropna(subset=["pred_revenue", "risk_level"]).copy()
    if data.empty:
        st.info("No valid budget and forecast pairs match the filters.")
        return
    fig = px.scatter(data, x="budget", y="pred_revenue", color="risk_level",
                     color_discrete_map=RISK_COLORS, category_orders={"risk_level": RISK_ORDER},
                     hover_name="title", hover_data={"greenlight_score": ":.1f", "release_year": ":.0f",
                                                    "budget": ":$,.0f", "pred_revenue": ":$,.0f"},
                     labels={"budget": "Production budget (USD)", "pred_revenue": "Predicted revenue (USD)",
                             "risk_level": "Risk", "greenlight_score": "Score", "release_year": "Year"},
                     opacity=.55)
    fig.update_traces(marker=dict(size=6, line=dict(width=0)))
    max_axis = max(data["budget"].max(), data["pred_revenue"].max())
    fig.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis,
                  line=dict(color=MUTED, dash="dot", width=1.5))
    fig.update_xaxes(tickprefix="$", tickformat=".2s", rangemode="tozero")
    fig.update_yaxes(tickprefix="$", tickformat=".2s", rangemode="tozero")
    chart(fig, 420)


def project_table(df, limit=None, detailed=False):
    columns = ["title", "release_year", "budget", "pred_revenue", "roi_expected",
               "risk_level", "greenlight_score"]
    if detailed:
        columns += ["revenue", "risk_prob_loss", "market_fit", "roi_conservative",
                    "roi_upside", "genres_cat", "director"]
    ranked = df.sort_values("greenlight_score", ascending=False).copy()
    if limit:
        ranked = ranked.head(limit)
    ranked = ranked[columns].reset_index(drop=True)
    ranked.index += 1
    ranked.index.name = "Rank"
    config = {
        "title": st.column_config.TextColumn("Film", width="large"),
        "release_year": st.column_config.NumberColumn("Year", format="%d"),
        "budget": st.column_config.TextColumn("Budget"),
        "pred_revenue": st.column_config.TextColumn("Pred. revenue"),
        "revenue": st.column_config.TextColumn("Historical revenue"),
        "risk_level": st.column_config.TextColumn("Risk"),
        "greenlight_score": st.column_config.ProgressColumn("Greenlight score", min_value=0, max_value=100, format="%.1f"),
        "roi_expected": st.column_config.TextColumn("Expected ROI"),
        "roi_conservative": st.column_config.TextColumn("Conservative ROI"),
        "roi_upside": st.column_config.TextColumn("Upside ROI"),
        "risk_prob_loss": st.column_config.TextColumn("Loss probability"),
        "market_fit": st.column_config.TextColumn("Market fit proxy"),
        "genres_cat": st.column_config.TextColumn("Genres"),
        "director": st.column_config.TextColumn("Director"),
    }
    for c in ["budget", "pred_revenue", "revenue"]:
        if c in ranked:
            ranked[c] = ranked[c].map(money)
    for c in ["roi_expected", "roi_conservative", "roi_upside", "risk_prob_loss", "market_fit"]:
        if c in ranked:
            ranked[c] = ranked[c].map(pct)
    def risk_style(v):
        return f"color:{RISK_COLORS.get(str(v), TEXT)};font-weight:600"
    styled = ranked.style.map(risk_style, subset=["risk_level"]) if hasattr(ranked.style, "map") else ranked.style.applymap(risk_style, subset=["risk_level"])
    st.dataframe(styled, column_config=config, use_container_width=True,
                 height=min(520, 36 + 35 * max(1, len(ranked))))


def header(title, subtitle, filtered, total):
    st.markdown(f'<div class="page-title">{html.escape(title)}</div><div class="page-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="context">{len(filtered):,} of {total:,} film records in current selection &nbsp; • &nbsp; Historical analysis</div>', unsafe_allow_html=True)


def overview(df, total):
    header("Executive overview", "Project screening, portfolio exposure and historical greenlight signals.", df, total)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Films analysed", f"{len(df):,}")
    k2.metric("Mean greenlight score", number(df["greenlight_score"].mean()) + " / 100" if df["greenlight_score"].notna().any() else "—")
    k3.metric("Median predicted revenue", money(df["pred_revenue"].median()))
    risks = df["risk_level"].dropna()
    k4.metric("Low-risk share", pct(risks.eq("Low").mean()))
    left, right = st.columns([1, 1.65])
    with left:
        with st.container(border=True):
            section("Portfolio risk", "Model-assigned categories")
            risk_chart(df)
    with right:
        with st.container(border=True):
            section("Greenlight score by release year", "Annual historical film averages")
            trend_chart(df)
    with st.container(border=True):
        section("Top greenlight candidates", "Highest model scores among the current selection.")
        project_table(df, limit=10)


def financial(df, total):
    header("Financial & ROI analysis", "Explore estimated returns and budget-to-revenue relationships.", df, total)
    valid = valid_financials(df)
    a, b, c = st.columns(3)
    a.metric("Median budget", money(valid["budget"].median()))
    b.metric("Median forecast revenue", money(valid["pred_revenue"].median()))
    c.metric("Median expected ROI", pct(valid["roi_expected"].median()))
    with st.container(border=True):
        section("ROI scenarios for top-ranked films", "Conservative: 75% · Expected: 100% · Upside: 135% of predicted revenue.")
        roi_chart(df)
        st.caption("Scenarios are fixed multipliers, not statistical prediction intervals. Films without positive budgets are excluded.")
    with st.container(border=True):
        section("Budget vs predicted revenue", "The dashed line marks equal production budget and predicted gross revenue.")
        scatter_chart(df)
    st.caption("ROI = (gross revenue − production budget) / production budget; it excludes marketing, distribution and other costs.")


def risk_page(df, total):
    header("Risk & greenlight decisions", "Inspect model-assigned loss risk and compare ranked historical films.", df, total)
    a, b, c = st.columns(3)
    levels = df["risk_level"].dropna()
    a.metric("Low risk", f"{int(levels.eq('Low').sum()):,}")
    b.metric("Medium risk", f"{int(levels.eq('Medium').sum()):,}")
    c.metric("High risk", f"{int(levels.eq('High').sum()):,}")
    with st.container(border=True):
        section("Risk distribution", "Low ≤ 33%, medium > 33% to 66%, high > 66% estimated probability of revenue below budget.")
        risk_chart(df)
    with st.container(border=True):
        section("Candidate comparison", "Choose up to four films from the 100 highest-scored records in the current selection.")
        pool = df.sort_values("greenlight_score", ascending=False).head(100).reset_index(drop=True)
        labels = [f"{r.title} ({int(r.release_year) if pd.notna(r.release_year) else 'Unknown year'}) · #{i+1}" for i, r in pool.iterrows()]
        chosen = st.multiselect("Films", list(range(len(pool))), default=list(range(min(2,len(pool)))),
                                format_func=lambda i: labels[i], max_selections=4)
        if chosen:
            project_table(pool.iloc[chosen], detailed=True)
        else:
            st.info("Select at least one film to compare.")
    with st.container(border=True):
        section("Ranked candidate explorer", "Ranked by the existing 0–100 composite greenlight score.")
        project_table(df, detailed=True)


def model_page(df, total, metrics):
    header("Machine learning performance", "Held-out evaluation of the original revenue and risk models.", df, total)
    a, b, c = st.columns(3)
    a.metric("Revenue MAE", money(metrics.get("revenue_mae_$")), help="Mean absolute error on the held-out test set, measured in dollars.")
    b.metric("Revenue R² (log scale)", number(metrics.get("revenue_r2_log"), 3), help="Coefficient of determination on log1p revenue, not on raw dollars.")
    c.metric("Risk ROC-AUC", number(metrics.get("risk_auc"), 3), help="Discrimination of loss versus non-loss cases on the test set.")
    with st.container(border=True):
        section("Evaluation sample", "The original pipeline uses an 80/20 random split. These metrics remain unchanged when dashboard filters change.")
        train, test = st.columns(2)
        train.metric("Training records", f"{metrics.get('n_train', 0):,}")
        test.metric("Test records", f"{metrics.get('n_test', 0):,}")
    with st.container(border=True):
        section("Greenlight score methodology", "Existing model weighting; displayed here without changes to the underlying formula.")
        weights = pd.DataFrame({"Component": ["Expected return", "Loss-risk score", "Market fit proxy"], "Weight": [.55,.30,.15]})
        fig = px.bar(weights, y="Component", x="Weight", orientation="h", text_auto=".0%",
                     color_discrete_sequence=[TEAL])
        fig.update_xaxes(tickformat=".0%", range=[0, 0.72])
        fig.update_yaxes(title=None, autorange="reversed")
        chart(fig, 250)
    with st.container(border=True):
        section("Interpretation & limitations")
        st.markdown("""
- Revenue and risk use histogram gradient boosting with numerical and categorical features.
- Popularity, vote counts and ratings can reflect post-release information. Consequently, these results are retrospective and do **not** establish performance for unseen pre-production films.
- Global preprocessing and randomly splitting records rather than using a future-year holdout may create optimistic evaluation; duplicate titles from source merges are also possible.
- Loss probability is model-estimated, not necessarily calibrated. The model labels loss using gross revenue below production budget, not audited net profit.
- Market fit is a popularity/vote proxy. Scenario multipliers and the composite score are modelling assumptions.
- Validate prospectively using only information available before release before using scores for real film approvals.
        """)


PAGES = ["Executive overview", "Financial & ROI analysis", "Risk & greenlight decisions", "Machine learning performance"]
st.sidebar.markdown('<div class="brand"><span class="brand-accent">FILM</span> INTELLIGENCE</div>', unsafe_allow_html=True)
st.sidebar.caption("Film portfolio analytics")
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed", key="navigation")

try:
    scored, metrics = load_dashboard_data()
except Exception as exc:
    st.error("Could not load the original data pipeline. Run this application from your Movie_Dashboard folder and check that the data subfolder contains all four expected CSV files.")
    with st.expander("Technical error"):
        st.exception(exc)
    st.stop()

years = sorted(scored["release_year"].dropna().astype(int).unique().tolist())
st.sidebar.divider()
st.sidebar.subheader("Portfolio filters")

def reset_filters():
    for key in ["years", "risks", "min_score", "director", "film_search", "comparison"]:
        st.session_state.pop(key, None)

st.sidebar.button("Reset filters", on_click=reset_filters, use_container_width=True)
filtered = scored.copy()
if len(years) > 1:
    selection = st.sidebar.slider("Release year", min(years), max(years),
                                  (min(years), max(years)), key="years")
    if selection != (min(years), max(years)):
        filtered = filtered[filtered["release_year"].between(*selection)]
risk_selection = st.sidebar.multiselect("Risk categories", RISK_ORDER, default=RISK_ORDER, key="risks")
if set(risk_selection) != set(RISK_ORDER):
    filtered = filtered[filtered["risk_level"].isin(risk_selection)]
min_score = st.sidebar.slider("Minimum greenlight score", 0, 100, 0, key="min_score")
if min_score:
    filtered = filtered[filtered["greenlight_score"].ge(min_score)]
director = st.sidebar.text_input("Director search", placeholder="e.g. Christopher Nolan", key="director")
if director.strip():
    filtered = filtered[filtered["director"].astype("string").str.contains(director.strip(), case=False, regex=False, na=False)]
film = st.sidebar.text_input("Film title search", placeholder="Search film titles", key="film_search")
if film.strip():
    filtered = filtered[filtered["title"].astype("string").str.contains(film.strip(), case=False, regex=False, na=False)]
st.sidebar.caption(f"{len(filtered):,} of {len(scored):,} records")
st.sidebar.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"),
                           file_name="filtered_scored_projects.csv", mime="text/csv", use_container_width=True)
st.sidebar.caption("Historical prototype · Model estimates, not actual profit forecasts")

if filtered.empty and page != PAGES[3]:
    header(page, "No records match your selection.", filtered, len(scored))
    st.warning("Adjust or reset the portfolio filters to view results.")
elif page == PAGES[0]:
    overview(filtered, len(scored))
elif page == PAGES[1]:
    financial(filtered, len(scored))
elif page == PAGES[2]:
    risk_page(filtered, len(scored))
else:
    model_page(filtered, len(scored), metrics)
