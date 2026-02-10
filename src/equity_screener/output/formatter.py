"""Output formatting and export utilities."""

from pathlib import Path
from typing import Optional

import pandas as pd


class OutputFormatter:
    """Format and export screening results."""

    # Column display configuration
    DISPLAY_COLUMNS = {
        "overall_rank": "Rank",
        "tic": "Ticker",
        "conm": "Company",
        "mktcap_mm": "Mkt Cap ($M)",
        "composite_score": "Composite",
        "value_rank": "Value Rank",
        "quality_rank": "Quality Rank",
        "mispricing_rank": "Mispricing Rank",
        "ev_ebit": "EV/EBIT",
        "fcf_yield": "FCF Yield",
        "earnings_yield": "Earnings Yield",
        "roic": "ROIC",
        "gp_assets": "GP/Assets",
        "f_score": "F-Score",
        "analyst_count": "# Analysts",
        "insider_signal": "Insider Signal",
        "estimate_revision": "Est. Revision",
        "momentum": "12M Momentum",
    }

    # Numeric format configuration
    FORMAT_CONFIG = {
        "mktcap_mm": "{:,.0f}",
        "composite_score": "{:.1f}",
        "value_rank": "{:.1f}",
        "quality_rank": "{:.1f}",
        "mispricing_rank": "{:.1f}",
        "ev_ebit": "{:.1f}",
        "fcf_yield": "{:.1%}",
        "earnings_yield": "{:.1%}",
        "roic": "{:.1%}",
        "gp_assets": "{:.1%}",
        "f_score": "{:.0f}",
        "analyst_count": "{:.0f}",
        "insider_signal": "{:.0f}",
        "estimate_revision": "{:.1%}",
        "momentum": "{:.1%}",
    }

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir or "./output")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def format_display(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Format DataFrame for display with renamed columns and formatting.

        Args:
            df: Raw screening results DataFrame

        Returns:
            Formatted DataFrame for display
        """
        # Select columns that exist in the data
        cols_to_include = [c for c in self.DISPLAY_COLUMNS.keys() if c in df.columns]
        result = df[cols_to_include].copy()

        # Rename columns
        result = result.rename(columns={
            c: self.DISPLAY_COLUMNS[c] for c in cols_to_include
        })

        return result

    def to_csv(
        self,
        df: pd.DataFrame,
        filename: str,
        formatted: bool = False,
    ) -> Path:
        """
        Export results to CSV.

        Args:
            df: Screening results DataFrame
            filename: Output filename (will be placed in output_dir)
            formatted: If True, use display formatting

        Returns:
            Path to the output file
        """
        if formatted:
            df = self.format_display(df)

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)
        return output_path

    def to_excel(
        self,
        df: pd.DataFrame,
        filename: str,
        include_summary: bool = True,
    ) -> Path:
        """
        Export results to Excel with formatting.

        Args:
            df: Screening results DataFrame
            filename: Output filename
            include_summary: If True, add a summary sheet

        Returns:
            Path to the output file
        """
        output_path = self.output_dir / filename

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            # Main results sheet
            display_df = self.format_display(df)
            display_df.to_excel(writer, sheet_name="Screen Results", index=False)

            # Raw data sheet
            df.to_excel(writer, sheet_name="Raw Data", index=False)

            # Summary statistics sheet
            if include_summary:
                summary = self._create_summary(df)
                summary.to_excel(writer, sheet_name="Summary")

        return output_path

    def _create_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create summary statistics for the screen."""
        summary_data = {
            "Metric": [
                "Total Stocks",
                "Avg Market Cap ($M)",
                "Median Market Cap ($M)",
                "Avg Composite Score",
                "Avg Value Rank",
                "Avg Quality Rank",
                "Avg Mispricing Rank",
                "Stocks with Low Coverage",
                "Stocks with Insider Buying",
                "Avg F-Score",
            ],
            "Value": [
                len(df),
                df["mktcap_mm"].mean() if "mktcap_mm" in df.columns else None,
                df["mktcap_mm"].median() if "mktcap_mm" in df.columns else None,
                df["composite_score"].mean() if "composite_score" in df.columns else None,
                df["value_rank"].mean() if "value_rank" in df.columns else None,
                df["quality_rank"].mean() if "quality_rank" in df.columns else None,
                df["mispricing_rank"].mean() if "mispricing_rank" in df.columns else None,
                (df["analyst_count"] < 5).sum() if "analyst_count" in df.columns else None,
                (df["insider_signal"] > 0).sum() if "insider_signal" in df.columns else None,
                df["f_score"].mean() if "f_score" in df.columns else None,
            ]
        }

        return pd.DataFrame(summary_data).set_index("Metric")

    def print_summary(self, df: pd.DataFrame) -> None:
        """Print a formatted summary to console."""
        print("\n" + "=" * 60)
        print("EQUITY SCREEN RESULTS")
        print("=" * 60)

        print(f"\nTotal stocks: {len(df)}")

        if "mktcap_mm" in df.columns:
            print(f"Market cap range: ${df['mktcap_mm'].min():,.0f}M - ${df['mktcap_mm'].max():,.0f}M")

        if "composite_score" in df.columns:
            print(f"Composite score range: {df['composite_score'].min():.1f} - {df['composite_score'].max():.1f}")

        print("\nTop 10 Stocks:")
        print("-" * 60)

        display_cols = ["overall_rank", "tic", "conm", "mktcap_mm", "composite_score"]
        display_cols = [c for c in display_cols if c in df.columns]

        top10 = df.head(10)[display_cols].copy()
        if "mktcap_mm" in top10.columns:
            top10["mktcap_mm"] = top10["mktcap_mm"].apply(lambda x: f"${x:,.0f}M")
        if "composite_score" in top10.columns:
            top10["composite_score"] = top10["composite_score"].apply(lambda x: f"{x:.1f}")

        top10.columns = [self.DISPLAY_COLUMNS.get(c, c) for c in top10.columns]
        print(top10.to_string(index=False))

        print("\n" + "=" * 60)
