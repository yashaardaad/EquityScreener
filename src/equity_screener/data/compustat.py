"""Compustat annual fundamentals data loader."""

from typing import Optional

import pandas as pd

from ..connection.wrds_client import WRDSClient
from ..connection.cache_manager import CacheManager


class CompustatLoader:
    """Load and process Compustat annual fundamentals data."""

    QUERY = """
    SELECT gvkey, datadate, fyear, conm, tic,
           at, act, che, lct, dlc, dltt, seq,      -- Balance sheet
           sale, cogs, oiadp, dp, txt, pi, ni,     -- Income statement
           oancf, capx, csho,                       -- Cash flow & shares
           rect, invt, ap, ppent,                   -- Additional BS items
           xint, xsga                               -- Additional income items
    FROM comp.funda
    WHERE indfmt = 'INDL'
      AND datafmt = 'STD'
      AND consol = 'C'
      AND popsrc = 'D'
      AND curcd = 'USD'
      AND at > 0
      AND sale > 0
      AND datadate >= %(start_date)s
      AND datadate <= %(end_date)s
    ORDER BY gvkey, datadate
    """

    def __init__(
        self,
        client: Optional[WRDSClient] = None,
        cache: Optional[CacheManager] = None,
    ):
        self.client = client or WRDSClient()
        self.cache = cache or CacheManager()

    def load(
        self,
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Load Compustat annual fundamentals.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            force_refresh: If True, bypass cache

        Returns:
            DataFrame with fundamental data
        """
        cache_key = f"compustat_funda_{start_date}_{end_date}"

        def fetch():
            df = self.client.raw_sql(
                self.QUERY,
                params={"start_date": start_date, "end_date": end_date},
            )
            return self._process(df)

        return self.cache.get_or_fetch(cache_key, fetch, force_refresh)

    def _process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and process raw Compustat data."""
        df = df.copy()

        # Convert date columns
        df["datadate"] = pd.to_datetime(df["datadate"])

        # Fill NaN with 0 for optional fields used in calculations
        fill_zero_cols = ["che", "dlc", "dltt", "capx", "dp", "xint"]
        for col in fill_zero_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        # Calculate derived fields
        # Total debt
        df["total_debt"] = df["dlc"] + df["dltt"]

        # Working capital
        df["working_capital"] = df["act"] - df["lct"]

        # Net working capital (excl. cash and current debt)
        df["nwc"] = (df["act"] - df["che"]) - (df["lct"] - df["dlc"])

        # Invested capital
        df["invested_capital"] = df["total_debt"] + df["seq"] - df["che"]

        # Gross profit
        df["gross_profit"] = df["sale"] - df["cogs"].fillna(0)

        # NOPAT (Net Operating Profit After Tax) - using 25% tax rate assumption
        df["nopat"] = df["oiadp"] * 0.75

        # Free cash flow
        df["fcf"] = df["oancf"] - df["capx"]

        return df

    def get_latest_annual(self, as_of_date: str) -> pd.DataFrame:
        """
        Get the most recent annual data for each company as of given date.

        Args:
            as_of_date: Reference date in YYYY-MM-DD format

        Returns:
            DataFrame with one row per company (most recent fiscal year)
        """
        # Load 2 years of data to ensure we have latest available
        start = pd.Timestamp(as_of_date) - pd.DateOffset(years=2)
        df = self.load(start.strftime("%Y-%m-%d"), as_of_date)

        # Keep most recent fiscal year for each company
        df = df.sort_values("datadate").groupby("gvkey").last().reset_index()

        return df

    def get_with_prior_year(self, as_of_date: str) -> pd.DataFrame:
        """
        Get latest annual data with prior year for YoY calculations.

        Returns DataFrame with current and prior year columns (suffixed _prior).
        """
        start = pd.Timestamp(as_of_date) - pd.DateOffset(years=3)
        df = self.load(start.strftime("%Y-%m-%d"), as_of_date)

        # Sort and get latest two years per company
        df = df.sort_values(["gvkey", "datadate"])
        df["rank"] = df.groupby("gvkey").cumcount(ascending=False)

        current = df[df["rank"] == 0].drop(columns=["rank"])
        prior = df[df["rank"] == 1].drop(columns=["rank"])

        # Merge prior year data
        prior_cols = [
            "gvkey", "at", "seq", "sale", "cogs", "ni", "oancf",
            "total_debt", "gross_profit", "invested_capital", "dlc", "dltt",
            "act", "lct", "csho", "rect", "invt", "working_capital",
        ]
        prior = prior[[c for c in prior_cols if c in prior.columns]]
        prior = prior.rename(columns={c: f"{c}_prior" for c in prior.columns if c != "gvkey"})

        merged = current.merge(prior, on="gvkey", how="left")

        return merged
