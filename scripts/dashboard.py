#!/usr/bin/env python3
"""Interactive Streamlit dashboard for the equity screener."""

import os
import sys
from datetime import datetime, date
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Equity Screener",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def check_password() -> bool:
    """Return True if the user has entered the correct password."""

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if st.session_state["authenticated"]:
        return True

    st.title("Equity Screener Dashboard")
    st.markdown("Please enter the password to access this app.")

    password = st.text_input("Password", type="password", key="login_password")

    if st.button("Log in", type="primary"):
        if password == st.secrets["auth"]["password"]:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    return False


if not check_password():
    st.stop()


# ---------------------------------------------------------------------------
# Inject WRDS credentials from Streamlit secrets into environment
# so that WRDSClient (which reads os.getenv) picks them up automatically.
# ---------------------------------------------------------------------------
if "wrds" in st.secrets:
    os.environ.setdefault("WRDS_USER", st.secrets["wrds"]["username"])
    os.environ.setdefault("WRDS_PASSWORD", st.secrets["wrds"]["password"])


from equity_screener.screening.screener import EquityScreener, ScreenerConfig
from equity_screener.output.formatter import OutputFormatter

# ---------------------------------------------------------------------------
# Header (after auth)
# ---------------------------------------------------------------------------
st.title("Equity Screener Dashboard")

# Logout button in the top-right area
if st.sidebar.button("Log out"):
    st.session_state["authenticated"] = False
    st.rerun()

# ---------------------------------------------------------------------------
# Sidebar — Screening Parameters
# ---------------------------------------------------------------------------
st.sidebar.header("Screening Parameters")

as_of_date = st.sidebar.date_input(
    "As-of Date",
    value=date.today(),
)

top_n = st.sidebar.slider("Top N Results", min_value=10, max_value=500, value=50)

min_mktcap_mm = st.sidebar.number_input(
    "Min Market Cap ($M)",
    min_value=0,
    value=10_000,
    step=1_000,
    help="Minimum market cap in millions. 10,000 = $10B.",
)
# ScreenerConfig.min_mktcap is in CRSP thousands (mktcap_mm * 1000)
min_mktcap_thousands = min_mktcap_mm * 1_000

st.sidebar.subheader("Factor Weights")
value_weight = st.sidebar.slider("Value", 0.0, 1.0, 1 / 3, 0.05)
quality_weight = st.sidebar.slider("Quality", 0.0, 1.0, 1 / 3, 0.05)
mispricing_weight = st.sidebar.slider("Mispricing", 0.0, 1.0, 1 / 3, 0.05)

weight_sum = value_weight + quality_weight + mispricing_weight
if abs(weight_sum - 1.0) > 0.01:
    st.sidebar.warning(f"Weights sum to {weight_sum:.2f} (expected 1.0)")
else:
    st.sidebar.success(f"Weights sum to {weight_sum:.2f}")

force_refresh = st.sidebar.checkbox("Force Refresh (bypass cache)")

run_clicked = st.sidebar.button("Run Screen", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Sidebar — Post-Screening Filters
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("Post-Screening Filters")

ticker_search = st.sidebar.text_input("Ticker Search", "")
min_fscore = st.sidebar.slider("Min F-Score", 0, 9, 0)
insider_select = st.sidebar.multiselect(
    "Insider Signal",
    options=[-1, 0, 1],
    default=[-1, 0, 1],
)

max_ev_ebit = st.sidebar.number_input("Max EV/EBIT", value=0.0, step=5.0, help="0 = no filter")
min_fcf_yield = st.sidebar.number_input("Min FCF Yield", value=0.0, step=0.01, format="%.2f")
min_roic = st.sidebar.number_input("Min ROIC", value=0.0, step=0.01, format="%.2f")
min_earnings_yield = st.sidebar.number_input("Min Earnings Yield", value=0.0, step=0.01, format="%.2f")
min_gp_assets = st.sidebar.number_input("Min GP/Assets", value=0.0, step=0.01, format="%.2f")
low_coverage_only = st.sidebar.checkbox("Low Coverage Only")
momentum_range = st.sidebar.slider("Momentum Range", -1.0, 3.0, (-1.0, 3.0), 0.05)

# ---------------------------------------------------------------------------
# Run screener
# ---------------------------------------------------------------------------
if run_clicked:
    config = ScreenerConfig(
        min_mktcap=min_mktcap_thousands,
        value_weight=value_weight,
        quality_weight=quality_weight,
        mispricing_weight=mispricing_weight,
    )
    with st.spinner("Running equity screen..."):
        try:
            screener = EquityScreener(config=config)
            results = screener.run(
                as_of_date=as_of_date.strftime("%Y-%m-%d"),
                top_n=top_n,
                force_refresh=force_refresh,
            )
            st.session_state["results"] = results
            st.session_state["config"] = {
                "as_of_date": as_of_date.strftime("%Y-%m-%d"),
                "top_n": top_n,
                "min_mktcap_mm": min_mktcap_mm,
                "value_weight": value_weight,
                "quality_weight": quality_weight,
                "mispricing_weight": mispricing_weight,
            }
            st.success(f"Screen complete — {len(results)} stocks returned.")
        except Exception as e:
            # Reset the singleton so next attempt gets a fresh connection
            from equity_screener.connection.wrds_client import WRDSClient
            WRDSClient._connection = None
            WRDSClient._instance = None
            st.error(f"Error running screen: {e}")


# ---------------------------------------------------------------------------
# Apply post-screening filters
# ---------------------------------------------------------------------------
def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply post-screening filters to cached results."""
    filtered = df.copy()

    if ticker_search:
        mask = filtered["tic"].str.contains(ticker_search.upper(), na=False)
        filtered = filtered[mask]

    if "f_score" in filtered.columns:
        filtered = filtered[filtered["f_score"].fillna(0) >= min_fscore]

    if "insider_signal" in filtered.columns:
        filtered = filtered[filtered["insider_signal"].isin(insider_select)]

    if max_ev_ebit > 0 and "ev_ebit" in filtered.columns:
        filtered = filtered[filtered["ev_ebit"].fillna(0) <= max_ev_ebit]

    if min_fcf_yield != 0 and "fcf_yield" in filtered.columns:
        filtered = filtered[filtered["fcf_yield"].fillna(0) >= min_fcf_yield]

    if min_roic != 0 and "roic" in filtered.columns:
        filtered = filtered[filtered["roic"].fillna(0) >= min_roic]

    if min_earnings_yield != 0 and "earnings_yield" in filtered.columns:
        filtered = filtered[filtered["earnings_yield"].fillna(0) >= min_earnings_yield]

    if min_gp_assets != 0 and "gp_assets" in filtered.columns:
        filtered = filtered[filtered["gp_assets"].fillna(0) >= min_gp_assets]

    if low_coverage_only and "low_coverage" in filtered.columns:
        filtered = filtered[filtered["low_coverage"] == True]  # noqa: E712

    if "momentum" in filtered.columns:
        lo, hi = momentum_range
        filtered = filtered[filtered["momentum"].between(lo, hi)]

    return filtered


# ---------------------------------------------------------------------------
# Main area — tabs
# ---------------------------------------------------------------------------
if "results" not in st.session_state:
    st.info("Adjust parameters in the sidebar and click **Run Screen** to begin.")
    st.stop()

raw_results: pd.DataFrame = st.session_state["results"]
filtered = apply_filters(raw_results)

tab1, tab2, tab3, tab4 = st.tabs([
    "Results Table",
    "Factor Analysis",
    "Distributions",
    "Summary",
])

formatter = OutputFormatter()

# ---- Tab 1: Results Table ------------------------------------------------
with tab1:
    st.subheader(f"Screening Results ({len(filtered)} stocks)")

    display_df = formatter.format_display(filtered)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv_data = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_data,
        file_name=f"screen_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

# ---- Tab 2: Factor Analysis ---------------------------------------------
with tab2:
    st.subheader("Factor Analysis")

    if len(filtered) == 0:
        st.warning("No stocks match the current filters.")
    else:
        # Scatter: Composite Score vs Market Cap
        col1, col2 = st.columns(2)

        with col1:
            fig_scatter = px.scatter(
                filtered,
                x="mktcap_mm",
                y="composite_score",
                hover_data=["tic", "value_rank", "quality_rank", "mispricing_rank"],
                labels={
                    "mktcap_mm": "Market Cap ($M)",
                    "composite_score": "Composite Score",
                },
                title="Composite Score vs Market Cap",
                log_x=True,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Horizontal bar: Top 20 by composite score
        with col2:
            top20 = filtered.head(20).sort_values("composite_score")
            fig_bar = px.bar(
                top20,
                x="composite_score",
                y="tic",
                orientation="h",
                labels={
                    "composite_score": "Composite Score",
                    "tic": "Ticker",
                },
                title="Top 20 by Composite Score",
            )
            fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_bar, use_container_width=True)

        # Radar: Factor profile for selected stock
        st.markdown("---")
        st.subheader("Factor Profile")
        selected_ticker = st.selectbox(
            "Select a stock",
            options=filtered["tic"].tolist(),
        )

        if selected_ticker:
            row = filtered[filtered["tic"] == selected_ticker].iloc[0]
            radar_cols = ["value_rank", "quality_rank", "mispricing_rank"]
            radar_labels = ["Value", "Quality", "Mispricing"]
            radar_vals = [row.get(c, 0) for c in radar_cols]

            fig_radar = go.Figure(data=go.Scatterpolar(
                r=radar_vals + [radar_vals[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                name=selected_ticker,
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                title=f"{selected_ticker} — Factor Profile",
                showlegend=False,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

# ---- Tab 3: Distributions -----------------------------------------------
with tab3:
    st.subheader("Score Distributions")

    if len(filtered) == 0:
        st.warning("No stocks match the current filters.")
    else:
        # Histogram of composite scores
        fig_hist = px.histogram(
            filtered,
            x="composite_score",
            nbins=20,
            title="Distribution of Composite Scores",
            labels={"composite_score": "Composite Score"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Box plots of factor ranks
        rank_cols = ["value_rank", "quality_rank", "mispricing_rank"]
        available_ranks = [c for c in rank_cols if c in filtered.columns]

        if available_ranks:
            melted = filtered[available_ranks].melt(var_name="Factor", value_name="Rank")
            melted["Factor"] = melted["Factor"].map({
                "value_rank": "Value",
                "quality_rank": "Quality",
                "mispricing_rank": "Mispricing",
            })
            fig_box = px.box(
                melted,
                x="Factor",
                y="Rank",
                title="Factor Rank Distributions",
            )
            st.plotly_chart(fig_box, use_container_width=True)

# ---- Tab 4: Summary -----------------------------------------------------
with tab4:
    st.subheader("Summary Statistics")

    if len(filtered) == 0:
        st.warning("No stocks match the current filters.")
    else:
        summary = formatter._create_summary(filtered)
        st.dataframe(summary, use_container_width=True)

    # Config metrics
    st.markdown("---")
    st.subheader("Current Configuration")
    cfg = st.session_state.get("config", {})
    if cfg:
        c1, c2, c3 = st.columns(3)
        c1.metric("As-of Date", cfg.get("as_of_date", "—"))
        c2.metric("Top N", cfg.get("top_n", "—"))
        c3.metric("Min Mkt Cap ($M)", f"{cfg.get('min_mktcap_mm', 0):,}")

        c4, c5, c6 = st.columns(3)
        c4.metric("Value Weight", f"{cfg.get('value_weight', 0):.2f}")
        c5.metric("Quality Weight", f"{cfg.get('quality_weight', 0):.2f}")
        c6.metric("Mispricing Weight", f"{cfg.get('mispricing_weight', 0):.2f}")
