"""Main equity screening engine."""

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..connection.wrds_client import WRDSClient
from ..connection.cache_manager import CacheManager
from ..data.compustat import CompustatLoader
from ..data.crsp import CRSPLoader
from ..data.linker import CRSPCompustatLinker
from ..data.ibes import IBESLoader
from ..data.insider import InsiderLoader
from ..factors.value import ValueFactors
from ..factors.quality import QualityFactors
from ..factors.mispricing import MispricingFactors


@dataclass
class ScreenerConfig:
    """Configuration for the equity screener."""

    # Market cap filter (in thousands for CRSP)
    min_mktcap: float = 10_000_000  # $10B

    # Factor weights for composite score
    value_weight: float = 1 / 3
    quality_weight: float = 1 / 3
    mispricing_weight: float = 1 / 3

    # Insider lookback period (days)
    insider_lookback_days: int = 90

    # Estimate revision lookback (months)
    revision_lookback_months: int = 3

    # Winsorization percentile
    winsorize_pct: float = 0.01


class EquityScreener:
    """
    Main screening engine that orchestrates data loading and factor calculation.

    Combines Compustat fundamentals, CRSP market data, IBES estimates,
    and insider transactions to identify potentially mispriced equities.
    """

    def __init__(
        self,
        config: Optional[ScreenerConfig] = None,
        client: Optional[WRDSClient] = None,
        cache: Optional[CacheManager] = None,
    ):
        self.config = config or ScreenerConfig()
        self.client = client or WRDSClient()
        self.cache = cache or CacheManager()

        # Initialize data loaders
        self.compustat = CompustatLoader(self.client, self.cache)
        self.crsp = CRSPLoader(self.client, self.cache)
        self.linker = CRSPCompustatLinker(self.client, self.cache)
        self.ibes = IBESLoader(self.client, self.cache)
        self.insider = InsiderLoader(self.client, self.cache)

        # Initialize factor calculators
        self.value_factors = ValueFactors(self.config.winsorize_pct)
        self.quality_factors = QualityFactors(self.config.winsorize_pct)
        self.mispricing_factors = MispricingFactors(self.config.winsorize_pct)

    def run(
        self,
        as_of_date: str,
        top_n: int = 50,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Run the equity screen as of a specific date.

        Args:
            as_of_date: Reference date in YYYY-MM-DD format
            top_n: Number of top-ranked stocks to return
            force_refresh: If True, bypass cache for all data

        Returns:
            DataFrame with screened stocks and all factors
        """
        print(f"Running equity screen as of {as_of_date}...")

        # Step 1: Load and merge fundamental + market data
        print("Loading Compustat fundamentals...")
        fundamentals = self.compustat.get_with_prior_year(as_of_date)

        print("Loading CRSP market data...")
        market_data = self.crsp.get_latest(as_of_date, self.config.min_mktcap)

        print("Linking CRSP-Compustat...")
        merged = self._merge_fundamental_market(fundamentals, market_data)
        print(f"  Merged universe: {len(merged)} stocks")

        # Step 2: Add IBES analyst coverage and revisions
        print("Loading IBES analyst data...")
        merged = self._add_analyst_data(merged, as_of_date)

        # Step 3: Add insider transaction data
        print("Loading insider transaction data...")
        merged = self._add_insider_data(merged, as_of_date)

        # Step 4: Add momentum for divergence calculation
        print("Calculating momentum...")
        merged = self._add_momentum(merged, as_of_date)

        # Step 5: Calculate all factors
        print("Calculating value factors...")
        value_df = self.value_factors.calculate_all(merged)

        print("Calculating quality factors...")
        quality_df = self.quality_factors.calculate_all(merged)

        print("Calculating mispricing factors...")
        mispricing_df = self.mispricing_factors.calculate_all(merged)

        # Step 6: Combine results
        result = pd.concat([
            merged[["gvkey", "permno", "tic", "conm", "datadate", "mktcap_mm"]],
            value_df,
            quality_df,
            mispricing_df,
        ], axis=1)

        # Step 7: Calculate composite score
        result["composite_score"] = (
            self.config.value_weight * result["value_rank"].fillna(50) +
            self.config.quality_weight * result["quality_rank"].fillna(50) +
            self.config.mispricing_weight * result["mispricing_rank"].fillna(50)
        )

        # Step 8: Rank and filter
        result = result.sort_values("composite_score", ascending=False)
        result["overall_rank"] = range(1, len(result) + 1)

        # Return top N
        top_results = result.head(top_n).copy()

        print(f"Screen complete. Returning top {len(top_results)} stocks.")
        return top_results

    def _merge_fundamental_market(
        self,
        fundamentals: pd.DataFrame,
        market_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Merge Compustat fundamentals with CRSP market data."""
        # Link Compustat to CRSP
        fundamentals_linked = self.linker.link_compustat_to_crsp(fundamentals)

        # Merge with market data
        merged = fundamentals_linked.merge(
            market_data[["permno", "prc", "mktcap", "mktcap_mm", "ticker", "mthcaldt"]],
            on="permno",
            how="inner",
        )

        # Use CRSP market cap (more current than Compustat)
        # Convert to same units as Compustat (millions)
        merged["mktcap"] = merged["mktcap_mm"]

        return merged

    def _add_analyst_data(
        self,
        df: pd.DataFrame,
        as_of_date: str,
    ) -> pd.DataFrame:
        """Add IBES analyst coverage and estimate revision data."""
        # Get coverage
        coverage = self.ibes.get_coverage(as_of_date)

        # Get revisions
        revisions = self.ibes.get_estimate_revisions(
            as_of_date,
            self.config.revision_lookback_months,
        )

        # Merge coverage (using ticker match)
        if "tic" in df.columns:
            df = df.merge(
                coverage[["ticker", "analyst_count", "low_coverage"]],
                left_on="tic",
                right_on="ticker",
                how="left",
            )
            if "ticker_y" in df.columns:
                df = df.drop(columns=["ticker_y"])
                if "ticker_x" in df.columns:
                    df = df.rename(columns={"ticker_x": "ticker"})
            elif "ticker" in df.columns and "tic" in df.columns:
                df = df.drop(columns=["ticker"])

            # Merge revisions
            df = df.merge(
                revisions,
                left_on="tic",
                right_on="ticker",
                how="left",
            )
            if "ticker" in df.columns:
                df = df.drop(columns=["ticker"])

        # Fill missing coverage with 0 (unknown = potentially under-covered)
        df["analyst_count"] = df["analyst_count"].fillna(0)
        df["low_coverage"] = df["low_coverage"].fillna(True)
        df["estimate_revision"] = df["estimate_revision"].fillna(0)

        return df

    def _add_insider_data(
        self,
        df: pd.DataFrame,
        as_of_date: str,
    ) -> pd.DataFrame:
        """Add insider transaction signals."""
        insider_data = self.insider.get_net_buying(
            as_of_date,
            self.config.insider_lookback_days,
        )

        # Need to match on CUSIP - get from CRSP if available
        # For now, merge on cusip from IBES if available, otherwise skip
        if "cusip" in df.columns:
            df = df.merge(
                insider_data[["cusip", "insider_signal", "net_value"]],
                on="cusip",
                how="left",
            )
        else:
            # Create empty columns
            df["insider_signal"] = 0
            df["net_value"] = 0

        df["insider_signal"] = df["insider_signal"].fillna(0)

        return df

    def _add_momentum(
        self,
        df: pd.DataFrame,
        as_of_date: str,
    ) -> pd.DataFrame:
        """Add price momentum for divergence calculation."""
        momentum = self.crsp.calculate_momentum(
            as_of_date,
            lookback_months=12,
            skip_months=1,
            min_mktcap=self.config.min_mktcap,
        )

        df = df.merge(momentum, on="permno", how="left")
        df["momentum"] = df["momentum"].fillna(0)

        return df

    def get_factor_exposures(self, result: pd.DataFrame) -> pd.DataFrame:
        """
        Summarize factor exposures for the screened universe.

        Returns statistics for each factor (mean, median, std).
        """
        factor_cols = [col for col in result.columns if not col.endswith("_rank")
                       and col not in ["gvkey", "permno", "tic", "conm", "datadate",
                                       "mktcap_mm", "composite_score", "overall_rank"]]

        stats = result[factor_cols].describe().T
        return stats
