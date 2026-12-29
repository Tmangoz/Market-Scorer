import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from ingest_cny import build_scored_dataset
from model import run_sleeper_model

st.set_page_config(
    page_title="CNY Market Scorer",
    page_icon="📍",
    layout="wide",
)

ZIP_COORDS = {
    "13041": (43.1537, -76.1408),
    "13090": (43.1337, -76.2108),
    "13088": (43.1065, -76.2177),
    "13027": (43.1587, -76.3327),
    "13039": (43.1731, -76.1180),
    "13029": (43.2370, -76.1424),
    "13036": (43.2856, -76.1469),
    "13135": (43.2312, -76.2999),
    "13069": (43.3228, -76.4172),
    "13126": (43.4553, -76.5105),
    "13031": (43.0392, -76.3052),
    "13057": (43.0642, -76.0713),
    "13066": (43.0298, -76.0046),
    "13104": (43.0012, -75.9777),
    "13202": (43.0481, -76.1474),
    "13203": (43.0617, -76.1355),
    "13204": (43.0470, -76.1830),
    "13205": (43.0080, -76.1440),
    "13206": (43.0715, -76.1055),
    "13208": (43.0812, -76.1430),
    "13210": (43.0362, -76.1260),
    "13212": (43.1184, -76.1433),
    "13214": (43.0428, -76.0680),
    "13215": (43.0031, -76.2085),
    "13219": (43.0537, -76.2280),
    "13224": (43.0376, -76.1016),
}

DEFAULT_TAX_RATES = {
    "13041": 2.55, "13090": 2.65, "13088": 2.75, "13027": 2.50,
    "13039": 2.45, "13029": 2.50, "13036": 2.35, "13135": 2.45,
    "13069": 3.10, "13126": 2.85, "13031": 2.60, "13057": 2.70,
    "13066": 2.55, "13104": 2.50, "13202": 2.85, "13203": 2.85,
    "13204": 2.85, "13205": 2.85, "13206": 2.85, "13208": 2.85,
    "13210": 2.85, "13212": 2.65, "13214": 2.75, "13215": 2.60,
    "13219": 2.95, "13224": 2.85,
}

CSV_PATH = os.path.join(os.path.dirname(__file__), "cny_micron_scores.csv")


def min_max(series: pd.Series, invert: bool = False) -> pd.Series:
    s_min, s_max = series.min(), series.max()
    if pd.isna(s_min) or pd.isna(s_max) or s_max == s_min:
        return pd.Series(50.0, index=series.index)
    norm = (series - s_min) / (s_max - s_min)
    return (1.0 - norm) * 100.0 if invert else norm * 100.0


def monthly_pi(loan_amount: float, annual_rate_pct: float, years: int = 30) -> float:
    if loan_amount <= 0:
        return 0.0
    r = (annual_rate_pct / 100.0) / 12.0
    n = years * 12
    if r == 0:
        return loan_amount / n
    return loan_amount * (r * (1 + r) ** n) / ((1 + r) ** n - 1)


@st.cache_data(ttl=86400)
def load_data() -> pd.DataFrame:
    needs_refresh = not os.path.exists(CSV_PATH)

    if not needs_refresh:
        df = pd.read_csv(CSV_PATH, dtype={"zip_code": str})
        if "value_cagr_pct" not in df.columns or df["value_cagr_pct"].isna().all():
            needs_refresh = True

    if needs_refresh:
        df = build_scored_dataset()
        df["zip_code"] = df["zip_code"].astype(str)
        df.to_csv(CSV_PATH, index=False)

    if "eff_tax_rate_pct" not in df.columns:
        df["eff_tax_rate_pct"] = df["zip_code"].map(lambda z: DEFAULT_TAX_RATES.get(z, 2.65))
    for c in ("value_cagr_pct", "rent_cagr_pct", "income_cagr_pct", "base_year"):
        if c not in df.columns:
            df[c] = np.nan

    df["lat"] = df["zip_code"].map(lambda z: ZIP_COORDS.get(z, (43.05, -76.15))[0])
    df["lon"] = df["zip_code"].map(lambda z: ZIP_COORDS.get(z, (43.05, -76.15))[1])
    return df


# Sidebar Force Refresh Button (runs before loading cached data)
if st.sidebar.button("🔄 Refresh Census Data"):
    with st.spinner("Fetching fresh ACS 2024 + 2019 baseline from Census API..."):
        if os.path.exists(CSV_PATH):
            os.remove(CSV_PATH)
        st.cache_data.clear()
        fresh_df = build_scored_dataset()
        fresh_df["zip_code"] = fresh_df["zip_code"].astype(str)
        fresh_df.to_csv(CSV_PATH, index=False)
    base_label = (
        int(fresh_df["base_year"].iloc[0])
        if "base_year" in fresh_df.columns and fresh_df["base_year"].notna().any()
        else "None"
    )
    st.sidebar.success(
        f"Updated! ACS {int(fresh_df['acs_year'].iloc[0])} (Baseline: {base_label})"
    )
    st.rerun()

df = load_data()

acs_yr = int(df["acs_year"].iloc[0]) if "acs_year" in df.columns and df["acs_year"].notna().any() else "Latest"
base_yr = int(df["base_year"].iloc[0]) if "base_year" in df.columns and df["base_year"].notna().any() else "N/A"

st.title("CNY Market Scorer")
st.caption(
    f"Open-data real estate & commute scoring across Onondaga and Oswego Counties "
    f"(U.S. Census ACS 5-Year: {base_yr} → {acs_yr} momentum + White Pine Commerce Park proximity + est. property taxes)."
)

# Sidebar Controls
st.sidebar.header("Filters")
counties = st.sidebar.multiselect(
    "Counties",
    options=sorted(df["county_name"].unique()),
    default=sorted(df["county_name"].unique()),
)
max_miles = st.sidebar.slider("Max distance to Clay Megafab (miles)", 2.0, 25.0, 20.0, step=0.5)

st.sidebar.divider()
st.sidebar.header("Custom Score Weights")
w_prox = st.sidebar.slider("Micron Proximity", 0, 100, 30)
w_yield = st.sidebar.slider("Gross Rent Yield", 0, 100, 25)
w_afford = st.sidebar.slider("Affordability (Price / Income)", 0, 100, 20)
w_tight = st.sidebar.slider("Tight Vacancy", 0, 100, 15)
w_inc = st.sidebar.slider("Median Income", 0, 100, 10)
total_w = max(w_prox + w_yield + w_afford + w_tight + w_inc, 1)

filtered = df[(df["county_name"].isin(counties)) & (df["dist_to_clay_miles"] <= max_miles)].copy()

if filtered.empty:
    st.warning("No ZIP codes match your filters. Widen the distance or county selection.")
    st.stop()

# Normalized sub-scores (also reused for Radar chart)
filtered["s_prox"] = min_max(filtered["dist_to_clay_miles"], invert=True)
filtered["s_yield"] = min_max(filtered["gross_rent_yield_pct"], invert=False)
filtered["s_afford"] = min_max(filtered["price_to_income"], invert=True)
filtered["s_tight"] = min_max(filtered["vacancy_rate_pct"], invert=True)
filtered["s_inc"] = min_max(filtered["median_income"], invert=False)

filtered["live_score"] = (
    (w_prox / total_w) * filtered["s_prox"]
    + (w_yield / total_w) * filtered["s_yield"]
    + (w_afford / total_w) * filtered["s_afford"]
    + (w_tight / total_w) * filtered["s_tight"]
    + (w_inc / total_w) * filtered["s_inc"]
).round(1)
filtered = filtered.sort_values("live_score", ascending=False).reset_index(drop=True)

tab_overview, tab_predict, tab_compare = st.tabs(
    ["Market Overview", "Predictions & Sleepers", "Compare & Cash Flow"]
)

# ---------------------------------------------------------
# TAB 1: MARKET OVERVIEW
# ---------------------------------------------------------
with tab_overview:
    top_zip = filtered.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top Ranked ZIP", f"{top_zip['zip_code']} ({top_zip['town_label']})", f"Score: {top_zip['live_score']}")
    c2.metric("ZIPs Shown", len(filtered))
    c3.metric("Avg Median Home Value", f"${filtered['median_home_value'].mean():,.0f}")
    c4.metric("Avg Gross Rent Yield", f"{filtered['gross_rent_yield_pct'].mean():.2f}%")

    col_map, col_chart = st.columns([1.3, 1])
    with col_map:
        st.subheader("Interactive Market Map")
        fig_map = px.scatter_map(
            filtered,
            lat="lat",
            lon="lon",
            color="live_score",
            size="live_score",
            hover_name="town_label",
            hover_data={
                "zip_code": True,
                "median_home_value": ":$,.0f",
                "median_gross_rent": ":$,.0f",
                "gross_rent_yield_pct": ":.2f%",
                "eff_tax_rate_pct": ":.2f%",
                "dist_to_clay_miles": ":.1f",
                "lat": False,
                "lon": False,
            },
            color_continuous_scale="Viridis",
            size_max=22,
            center={"lat": filtered["lat"].mean(), "lon": filtered["lon"].mean()},
            zoom=9.0,
            map_style="carto-darkmatter",
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=460)
        st.plotly_chart(fig_map, width="stretch")

    with col_chart:
        st.subheader("Top 12 ZIP Codes by Score")
        top12 = filtered.head(12).sort_values("live_score", ascending=True)
        fig_bar = px.bar(
            top12,
            x="live_score",
            y="town_label",
            orientation="h",
            color="live_score",
            color_continuous_scale="Viridis",
            text="live_score",
            labels={"live_score": "Score (0-100)", "town_label": ""},
        )
        fig_bar.update_layout(margin=dict(l=0, r=10, t=10, b=0), height=460, showlegend=False)
        st.plotly_chart(fig_bar, width="stretch")

    st.subheader("Full ZIP Code Breakdown")
    display_cols = [
        "zip_code", "town_label", "county_name", "live_score",
        "dist_to_clay_miles", "median_home_value", "median_gross_rent",
        "gross_rent_yield_pct", "eff_tax_rate_pct",
        "value_cagr_pct", "rent_cagr_pct",
        "vacancy_rate_pct", "price_to_income", "median_income",
    ]
    st.dataframe(
        filtered[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "zip_code": "ZIP",
            "town_label": "Town / Neighborhood",
            "county_name": "County",
            "live_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
            "dist_to_clay_miles": st.column_config.NumberColumn("Miles to Clay", format="%.1f mi"),
            "median_home_value": st.column_config.NumberColumn("Median Home Value", format="$%d"),
            "median_gross_rent": st.column_config.NumberColumn("Median Rent", format="$%d"),
            "gross_rent_yield_pct": st.column_config.NumberColumn("Gross Yield", format="%.2f%%"),
            "eff_tax_rate_pct": st.column_config.NumberColumn("Est. Tax Rate", format="%.2f%%"),
            "value_cagr_pct": st.column_config.NumberColumn("5yr Value/yr", format="%.1f%%"),
            "rent_cagr_pct": st.column_config.NumberColumn("5yr Rent/yr", format="%.1f%%"),
            "vacancy_rate_pct": st.column_config.NumberColumn("Vacancy", format="%.1f%%"),
            "price_to_income": st.column_config.NumberColumn("Price/Income", format="%.2fx"),
            "median_income": st.column_config.NumberColumn("Median Income", format="$%d"),
        },
    )

# ---------------------------------------------------------
# TAB 2: PREDICTIONS & SLEEPERS
# ---------------------------------------------------------
with tab_predict:
    st.subheader("Ridge Regression Sleeper Finder")
    st.write(
        "Compares each ZIP code's **actual median home value** against a **predicted fair value** "
        "modeled from income, rent, vacancy, owner occupancy, and distance to the Clay Megafab. "
        "ZIPs well **below** the diagonal line are undervalued sleeper candidates."
    )

    pred_df, meta = run_sleeper_model(df)
    pred_filtered = pred_df[
        (pred_df["county_name"].isin(counties)) & (pred_df["dist_to_clay_miles"] <= max_miles)
    ].copy()

    n_sleepers = int((pred_filtered["market_signal"] == "Sleeper (Undervalued)").sum())
    n_overheated = int((pred_filtered["market_signal"] == "Overheated / Pullback Risk").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sleeper Candidates", n_sleepers)
    m2.metric("Overheated / Pullback Risk", n_overheated)
    m3.metric("Model R² (Fit)", f"{meta['r2_score']:.3f}")
    m4.metric("RidgeCV Alpha", f"{meta['alpha']:.2f}")

    color_map = {
        "Sleeper (Undervalued)": "#16a34a",
        "Fair Value": "#64748b",
        "Overheated / Pullback Risk": "#dc2626",
    }
    fig_scat = px.scatter(
        pred_filtered,
        x="predicted_fair_value",
        y="median_home_value",
        color="market_signal",
        color_discrete_map=color_map,
        hover_name="town_label",
        hover_data={
            "zip_code": True,
            "residual_pct": ":.1f%",
            "value_cagr_pct": ":.1f%",
            "rent_cagr_pct": ":.1f%",
            "key_drivers": True,
            "market_signal": False,
        },
        labels={
            "predicted_fair_value": "Predicted Fair Home Value ($)",
            "median_home_value": "Actual Median Home Value ($)",
            "market_signal": "Signal",
        },
        height=460,
    )
    min_val = min(pred_filtered["predicted_fair_value"].min(), pred_filtered["median_home_value"].min()) * 0.92
    max_val = max(pred_filtered["predicted_fair_value"].max(), pred_filtered["median_home_value"].max()) * 1.05
    fig_scat.add_shape(
        type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val,
        line=dict(color="#94a3b8", dash="dash", width=1.5),
    )
    fig_scat.update_traces(marker=dict(size=12))
    st.plotly_chart(fig_scat, width="stretch")

    st.subheader("Sleeper & Risk Rankings")
    pred_cols = [
        "zip_code", "town_label", "market_signal", "median_home_value",
        "predicted_fair_value", "residual_pct", "value_cagr_pct", "rent_cagr_pct",
        "dist_to_clay_miles", "key_drivers",
    ]
    st.dataframe(
        pred_filtered[pred_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "zip_code": "ZIP",
            "town_label": "Town / Neighborhood",
            "market_signal": "Signal",
            "median_home_value": st.column_config.NumberColumn("Actual Value", format="$%d"),
            "predicted_fair_value": st.column_config.NumberColumn("Predicted Fair Value", format="$%d"),
            "residual_pct": st.column_config.NumberColumn("Gap vs Fair (%)", format="%.1f%%"),
            "value_cagr_pct": st.column_config.NumberColumn("5yr Value/yr", format="%.1f%%"),
            "rent_cagr_pct": st.column_config.NumberColumn("5yr Rent/yr", format="%.1f%%"),
            "dist_to_clay_miles": st.column_config.NumberColumn("Miles to Clay", format="%.1f mi"),
            "key_drivers": "Top Model Drivers",
        },
    )

    pred_csv = pred_filtered[pred_cols].to_csv(index=False).encode("utf-8")
    st.download_button("Download Predictions CSV", pred_csv, "cny_predictions_filtered.csv", "text/csv")

# ---------------------------------------------------------
# TAB 3: COMPARE ZIPS & CASH-FLOW ESTIMATOR
# ---------------------------------------------------------
with tab_compare:
    st.subheader("Side-by-Side ZIP Code Comparator")
    zip_labels = {
        row["zip_code"]: f"{row['zip_code']} — {row['town_label']}"
        for _, row in filtered.iterrows()
    }
    default_picks = list(filtered["zip_code"].head(3))
    selected_zips = st.multiselect(
        "Pick 2 to 3 ZIP codes to compare",
        options=list(zip_labels.keys()),
        default=default_picks,
        format_func=lambda z: zip_labels[z],
        max_selections=3,
    )

    if selected_zips:
        comp_df = filtered[filtered["zip_code"].isin(selected_zips)].copy()

        card_cols = st.columns(len(selected_zips))
        for col, z in zip(card_cols, selected_zips):
            r = comp_df[comp_df["zip_code"] == z].iloc[0]
            with col:
                st.markdown(f"**{r['zip_code']} ({r['town_label']})**")
                st.metric("Score", f"{r['live_score']:.1f}")
                st.metric("Median Home Value", f"${r['median_home_value']:,.0f}")
                st.metric("Median Rent", f"${r['median_gross_rent']:,.0f}/mo")
                st.metric("Gross Yield", f"{r['gross_rent_yield_pct']:.2f}%")
                st.metric("Est. Property Tax Rate", f"{r['eff_tax_rate_pct']:.2f}%")
                st.metric("Distance to Clay", f"{r['dist_to_clay_miles']:.1f} mi")

        radar_cats = ["Micron Proximity", "Rent Yield", "Affordability", "Tight Vacancy", "Income"]
        fig_radar = go.Figure()
        for z in selected_zips:
            r = comp_df[comp_df["zip_code"] == z].iloc[0]
            vals = [r["s_prox"], r["s_yield"], r["s_afford"], r["s_tight"], r["s_inc"], r["s_prox"]]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=radar_cats + [radar_cats[0]],
                    fill="toself",
                    name=f"{r['zip_code']} ({r['town_label']})",
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=420,
            margin=dict(l=40, r=40, t=30, b=30),
        )
        st.plotly_chart(fig_radar, width="stretch")
    else:
        st.info("Select at least one ZIP code above to compare.")

    st.divider()
    st.subheader("Mortgage & Cash-Flow Estimator")
    calc_zip = st.selectbox(
        "Select ZIP Code for Estimate",
        options=list(zip_labels.keys()),
        format_func=lambda z: zip_labels[z],
    )
    row = filtered[filtered["zip_code"] == calc_zip].iloc[0]

    i1, i2, i3, i4 = st.columns(4)
    purchase_price = i1.number_input(
        "Purchase Price ($)",
        min_value=25000,
        max_value=1500000,
        value=int(row["median_home_value"]),
        step=5000,
    )
    down_pct = i2.slider("Down Payment (%)", 3, 50, 20)
    rate_pct = i3.number_input("Interest Rate (%)", min_value=2.0, max_value=12.0, value=6.85, step=0.05)
    tax_rate = i4.number_input(
        "Est. Property Tax Rate (%)",
        min_value=0.5,
        max_value=5.0,
        value=float(row["eff_tax_rate_pct"]),
        step=0.05,
    )

    m_col1, m_col2, m_col3 = st.columns(3)
    monthly_rent = m_col1.number_input(
        "Expected Monthly Rent ($)",
        min_value=300,
        max_value=10000,
        value=int(row["median_gross_rent"]),
        step=50,
    )
    monthly_ins = m_col2.number_input("Insurance ($/mo)", min_value=25, max_value=500, value=120, step=10)
    maint_pct = m_col3.slider("Vacancy + Maintenance (% of Rent)", 0, 25, 10)

    loan = purchase_price * (1.0 - down_pct / 100.0)
    p_and_i = monthly_pi(loan, rate_pct, 30)
    monthly_tax = (purchase_price * (tax_rate / 100.0)) / 12.0
    total_piti = p_and_i + monthly_tax + monthly_ins
    maint_reserve = monthly_rent * (maint_pct / 100.0)
    monthly_cash_flow = monthly_rent - total_piti - maint_reserve

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Monthly P&I", f"${p_and_i:,.0f}")
    k2.metric("Monthly Taxes + Ins.", f"${(monthly_tax + monthly_ins):,.0f}")
    k3.metric("Total Monthly PITI", f"${total_piti:,.0f}")
    k4.metric(
        "Est. Monthly Cash Flow",
        f"${monthly_cash_flow:,.0f}/mo",
        delta="Positive" if monthly_cash_flow >= 0 else "Negative",
    )
    st.caption(
        "Estimates assume a 30-year fixed loan and omit PMI (typically applies if down payment < 20%) "
        "and closing costs. Verify exact town/school district tax bills before making an offer."
    )
