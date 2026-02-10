"""CRSP monthly stock data loader."""

from typing import Optional

import pandas as pd

from ..connection.wrds_client import WRDSClient
from ..connection.cache_manager import CacheManager


class CRSPLoader:
    """Load and process CRSP monthly stock data."""

    # Using crsp.msf_v2 for monthly stock file
    QUERY = """
    SELECT permno, permco, mthcaldt, mthret, mthretx, shrout,
           ABS(mthprc) AS prc,
           ABS(mthprc) * shrout AS mktcap,
           primaryexch, siccd, ticker
    FROM crsp.msf_v2
    WHERE mthcaldt >= %(start_date)s
      AND mthcaldt <= %(end_date)s
      AND shrout > 0
      AND ABS(mthprc) > 0
    ORDER BY permno, mthcaldt
    """

    # Query for filtering to large cap (>$1B)
    QUERY_LARGE_CAP = """
    SELECT permno, permco, mthcaldt, mthret, mthretx, shrout,
           ABS(mthprc) AS prc,
           ABS(mthprc) * shrout AS mktcap,
           primaryexch, siccd, ticker
    FROM crsp.msf_v2
    WHERE mthcaldt >= %(start_date)s
      AND mthcaldt <= %(end_date)s
      AND shrout > 0
      AND ABS(mthprc) > 0
      AND ABS(mthprc) * shrout >= %(min_mktcap)s
    ORDER BY permno, mthcaldt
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
        min_mktcap: float = 1_000_000,  # $1B in thousands (CRSP shrout is in thousands)
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Load CRSP monthly stock data.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            min_mktcap: Minimum market cap filter (in $thousands, default $1B)
            force_refresh: If True, bypass cache

        Returns:
            DataFrame with price and market cap data
        """
        cache_key = f"crsp_monthly_{start_date}_{end_date}_{min_mktcap}"

        def fetch():
            df = self.client.raw_sql(
                self.QUERY_LARGE_CAP,
                params={
                    "start_date": start_date,
                    "end_date": end_date,
                    "min_mktcap": min_mktcap,
                },
            )
            return self._process(df)

        return self.cache.get_or_fetch(cache_key, fetch, force_refresh)

    def _process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and process raw CRSP data."""
        df = df.copy()

        # Convert date
        df["mthcaldt"] = pd.to_datetime(df["mthcaldt"])

        # Convert market cap from thousands to millions
        df["mktcap_mm"] = df["mktcap"] / 1000

        # Filter out OTC and other non-major exchanges
        # primaryexch: N=NYSE, A=AMEX, Q=NASDAQ
        if "primaryexch" in df.columns:
            df = df[df["primaryexch"].isin(["N", "A", "Q"])]

        return df

    def get_latest(
        self,
        as_of_date: str,
        min_mktcap: float = 1_000_000,
    ) -> pd.DataFrame:
        """
        Get the most recent monthly data for each stock as of given date.

        Args:
            as_of_date: Reference date in YYYY-MM-DD format
            min_mktcap: Minimum market cap in thousands

        Returns:
            DataFrame with one row per permno
        """
        # Load 3 months to ensure we have data
        start = pd.Timestamp(as_of_date) - pd.DateOffset(months=3)
        df = self.load(
            start.strftime("%Y-%m-%d"),
            as_of_date,
            min_mktcap=min_mktcap,
        )

        # Keep most recent month for each permno
        df = df.sort_values("mthcaldt").groupby("permno").last().reset_index()

        return df

    def get_returns(
        self,
        start_date: str,
        end_date: str,
        min_mktcap: float = 1_000_000,
    ) -> pd.DataFrame:
        """
        Get monthly returns for calculating momentum and volatility.

        Returns DataFrame with permno, date, and returns.
        """
        df = self.load(start_date, end_date, min_mktcap)
        return df[["permno", "mthcaldt", "mthret", "mktcap_mm"]].copy()

    def calculate_momentum(
        self,
        as_of_date: str,
        lookback_months: int = 12,
        skip_months: int = 1,
        min_mktcap: float = 1_000_000,
    ) -> pd.DataFrame:
        """
        Calculate momentum (cumulative return over lookback period).

        Args:
            as_of_date: Reference date
            lookback_months: Total lookback period (default 12)
            skip_months: Recent months to skip (default 1 for reversal)
            min_mktcap: Minimum market cap filter

        Returns:
            DataFrame with permno and momentum values
        """
        start = pd.Timestamp(as_of_date) - pd.DateOffset(months=lookback_months + 1)
        end = pd.Timestamp(as_of_date) - pd.DateOffset(months=skip_months)

        df = self.get_returns(
            start.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
            min_mktcap,
        )

        # Calculate cumulative return
        df = df.dropna(subset=["mthret"])
        df["ret_plus_1"] = 1 + df["mthret"]

        momentum = (
            df.groupby("permno")["ret_plus_1"]
            .prod()
            .sub(1)
            .reset_index()
            .rename(columns={"ret_plus_1": "momentum"})
        )

        return momentum
