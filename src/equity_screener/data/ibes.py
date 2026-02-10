"""IBES analyst estimates data loader."""

from typing import Optional

import pandas as pd

from ..connection.wrds_client import WRDSClient
from ..connection.cache_manager import CacheManager


class IBESLoader:
    """Load and process IBES analyst estimates and coverage data."""

    # Summary statistics for EPS estimates
    SUMMARY_QUERY = """
    SELECT ticker, cusip, statpers, fpedats, fiscalp, fpi,
           meanest, medest, stdev, numest, actual
    FROM ibes.statsum_epsus
    WHERE statpers >= %(start_date)s
      AND statpers <= %(end_date)s
      AND fpi = '1'  -- Annual EPS forecast (1 = FY1)
      AND measure = 'EPS'
      AND curr_act = 'USD'
    ORDER BY ticker, statpers
    """

    # Analyst recommendations
    RECDSUM_QUERY = """
    SELECT ticker, statpers, meanrec, medrec, stdev, numrec
    FROM ibes.recdsum
    WHERE statpers >= %(start_date)s
      AND statpers <= %(end_date)s
    ORDER BY ticker, statpers
    """

    def __init__(
        self,
        client: Optional[WRDSClient] = None,
        cache: Optional[CacheManager] = None,
    ):
        self.client = client or WRDSClient()
        self.cache = cache or CacheManager()

    def load_estimates(
        self,
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Load IBES EPS estimate summary statistics.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            force_refresh: If True, bypass cache

        Returns:
            DataFrame with analyst estimate data
        """
        cache_key = f"ibes_estimates_{start_date}_{end_date}"

        def fetch():
            df = self.client.raw_sql(
                self.SUMMARY_QUERY,
                params={"start_date": start_date, "end_date": end_date},
            )
            return self._process_estimates(df)

        return self.cache.get_or_fetch(cache_key, fetch, force_refresh)

    def _process_estimates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process raw IBES estimate data."""
        df = df.copy()

        # Convert dates
        df["statpers"] = pd.to_datetime(df["statpers"])
        df["fpedats"] = pd.to_datetime(df["fpedats"])

        # Rename for clarity
        df = df.rename(columns={
            "numest": "analyst_count",
            "meanest": "mean_estimate",
            "medest": "median_estimate",
            "stdev": "estimate_stdev",
        })

        return df

    def load_recommendations(
        self,
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Load IBES analyst recommendation summary.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            force_refresh: If True, bypass cache

        Returns:
            DataFrame with recommendation data
        """
        cache_key = f"ibes_recdsum_{start_date}_{end_date}"

        def fetch():
            df = self.client.raw_sql(
                self.RECDSUM_QUERY,
                params={"start_date": start_date, "end_date": end_date},
            )
            return self._process_recommendations(df)

        return self.cache.get_or_fetch(cache_key, fetch, force_refresh)

    def _process_recommendations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process raw IBES recommendation data."""
        df = df.copy()
        df["statpers"] = pd.to_datetime(df["statpers"])
        return df

    def get_coverage(self, as_of_date: str) -> pd.DataFrame:
        """
        Get analyst coverage metrics as of a specific date.

        Returns DataFrame with ticker and coverage metrics:
        - analyst_count: Number of analysts covering
        - low_coverage: Boolean flag for <5 analysts
        """
        start = pd.Timestamp(as_of_date) - pd.DateOffset(months=6)
        df = self.load_estimates(start.strftime("%Y-%m-%d"), as_of_date)

        # Get most recent estimate summary for each ticker
        df = df.sort_values("statpers").groupby("ticker").last().reset_index()

        # Flag low coverage
        df["low_coverage"] = df["analyst_count"] < 5

        return df[["ticker", "cusip", "analyst_count", "low_coverage", "statpers"]]

    def get_estimate_revisions(
        self,
        as_of_date: str,
        lookback_months: int = 3,
    ) -> pd.DataFrame:
        """
        Calculate estimate revision momentum over lookback period.

        Returns DataFrame with:
        - estimate_revision: Percentage change in mean estimate
        - revision_direction: 1 (up), -1 (down), 0 (flat)
        """
        end = pd.Timestamp(as_of_date)
        start = end - pd.DateOffset(months=lookback_months + 1)

        df = self.load_estimates(start.strftime("%Y-%m-%d"), as_of_date)

        # Get earliest and latest estimates in period
        df = df.sort_values(["ticker", "statpers"])

        earliest = df.groupby("ticker").first().reset_index()
        latest = df.groupby("ticker").last().reset_index()

        # Calculate revision
        revisions = latest[["ticker"]].copy()
        revisions["est_current"] = latest["mean_estimate"]
        revisions["est_prior"] = earliest["mean_estimate"]

        revisions["estimate_revision"] = (
            (revisions["est_current"] - revisions["est_prior"])
            / revisions["est_prior"].abs()
        ).replace([float("inf"), float("-inf")], 0)

        revisions["revision_direction"] = revisions["estimate_revision"].apply(
            lambda x: 1 if x > 0.01 else (-1 if x < -0.01 else 0)
        )

        return revisions[["ticker", "estimate_revision", "revision_direction"]]
