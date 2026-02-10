"""Insider transaction data loader from Thomson Reuters (TFN)."""

from typing import Optional

import pandas as pd

from ..connection.wrds_client import WRDSClient
from ..connection.cache_manager import CacheManager


class InsiderLoader:
    """Load and process insider transaction data from TFN."""

    # Thomson Reuters Form 4 filings
    QUERY = """
    SELECT cusip6 AS cusip, trandate, shares, tprice AS price,
           acqdisp, personid AS cleession, formtype,
           rolecode1, rolecode2
    FROM tfn.table1
    WHERE trandate >= %(start_date)s
      AND trandate <= %(end_date)s
      AND formtype = '4'
      AND personid IS NOT NULL
      AND shares IS NOT NULL
      AND tprice > 0
    ORDER BY cusip6, trandate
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
        Load insider transaction data.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            force_refresh: If True, bypass cache

        Returns:
            DataFrame with insider transaction data
        """
        cache_key = f"insider_txns_{start_date}_{end_date}"

        def fetch():
            df = self.client.raw_sql(
                self.QUERY,
                params={"start_date": start_date, "end_date": end_date},
            )
            return self._process(df)

        return self.cache.get_or_fetch(cache_key, fetch, force_refresh)

    def _process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process raw insider transaction data."""
        df = df.copy()

        # Convert date
        df["trandate"] = pd.to_datetime(df["trandate"])

        # Determine if buy or sell
        # acqdisp: A = Acquisition (buy), D = Disposition (sell)
        df["is_buy"] = df["acqdisp"] == "A"
        df["is_sell"] = df["acqdisp"] == "D"

        # Calculate transaction value
        df["txn_value"] = df["shares"] * df["price"]

        # Signed shares/value (positive for buys, negative for sells)
        df["signed_shares"] = df["shares"].where(df["is_buy"], -df["shares"])
        df["signed_value"] = df["txn_value"].where(df["is_buy"], -df["txn_value"])

        # Flag officer/director transactions (most informative)
        officer_codes = ["CB", "CEO", "CFO", "CI", "CO", "CT", "D", "DO", "EVP", "O", "OD", "OP", "OT", "P", "S", "SVP", "VP"]
        df["is_officer"] = df["rolecode1"].isin(officer_codes) | df["rolecode2"].isin(officer_codes)

        return df

    def get_net_buying(
        self,
        as_of_date: str,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """
        Calculate net insider buying over lookback period.

        Args:
            as_of_date: Reference date
            lookback_days: Number of days to look back (default 90)

        Returns:
            DataFrame with:
            - cusip: Company identifier
            - net_shares: Net shares bought (buys - sells)
            - net_value: Net dollar value of transactions
            - buy_count: Number of buy transactions
            - sell_count: Number of sell transactions
            - net_buyers: Net number of unique buyers vs sellers
            - insider_signal: 1 (net buying), -1 (net selling), 0 (neutral)
        """
        end = pd.Timestamp(as_of_date)
        start = end - pd.DateOffset(days=lookback_days)

        df = self.load(start.strftime("%Y-%m-%d"), as_of_date)

        # Aggregate by company
        agg = df.groupby("cusip").agg(
            net_shares=("signed_shares", "sum"),
            net_value=("signed_value", "sum"),
            buy_count=("is_buy", "sum"),
            sell_count=("is_sell", "sum"),
            total_txns=("cusip", "count"),
        ).reset_index()

        # Calculate net buyers (unique insiders buying vs selling)
        buyers = df[df["is_buy"]].groupby("cusip")["cleession"].nunique().reset_index()
        buyers.columns = ["cusip", "unique_buyers"]

        sellers = df[df["is_sell"]].groupby("cusip")["cleession"].nunique().reset_index()
        sellers.columns = ["cusip", "unique_sellers"]

        agg = agg.merge(buyers, on="cusip", how="left")
        agg = agg.merge(sellers, on="cusip", how="left")
        agg["unique_buyers"] = agg["unique_buyers"].fillna(0)
        agg["unique_sellers"] = agg["unique_sellers"].fillna(0)
        agg["net_buyers"] = agg["unique_buyers"] - agg["unique_sellers"]

        # Generate signal
        # Positive signal if net buying > 0 and at least 2 more buyers than sellers
        agg["insider_signal"] = 0
        agg.loc[(agg["net_value"] > 0) & (agg["net_buyers"] >= 2), "insider_signal"] = 1
        agg.loc[(agg["net_value"] < 0) & (agg["net_buyers"] <= -2), "insider_signal"] = -1

        return agg

    def get_officer_buying(
        self,
        as_of_date: str,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """
        Calculate net officer/director buying (most informative signal).

        Returns same structure as get_net_buying but only for officer transactions.
        """
        end = pd.Timestamp(as_of_date)
        start = end - pd.DateOffset(days=lookback_days)

        df = self.load(start.strftime("%Y-%m-%d"), as_of_date)

        # Filter to officer transactions only
        df = df[df["is_officer"]]

        if df.empty:
            return pd.DataFrame(columns=[
                "cusip", "net_shares", "net_value", "buy_count", "sell_count",
                "net_buyers", "officer_signal"
            ])

        agg = df.groupby("cusip").agg(
            net_shares=("signed_shares", "sum"),
            net_value=("signed_value", "sum"),
            buy_count=("is_buy", "sum"),
            sell_count=("is_sell", "sum"),
        ).reset_index()

        # Count unique officers
        buyers = df[df["is_buy"]].groupby("cusip")["cleession"].nunique().reset_index()
        buyers.columns = ["cusip", "unique_buyers"]

        sellers = df[df["is_sell"]].groupby("cusip")["cleession"].nunique().reset_index()
        sellers.columns = ["cusip", "unique_sellers"]

        agg = agg.merge(buyers, on="cusip", how="left")
        agg = agg.merge(sellers, on="cusip", how="left")
        agg["unique_buyers"] = agg["unique_buyers"].fillna(0)
        agg["unique_sellers"] = agg["unique_sellers"].fillna(0)
        agg["net_buyers"] = agg["unique_buyers"] - agg["unique_sellers"]

        # Officer signal (stronger threshold)
        agg["officer_signal"] = 0
        agg.loc[(agg["net_value"] > 0) & (agg["net_buyers"] >= 1), "officer_signal"] = 1
        agg.loc[(agg["net_value"] < 0) & (agg["net_buyers"] <= -1), "officer_signal"] = -1

        return agg
