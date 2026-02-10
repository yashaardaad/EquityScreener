"""CRSP-Compustat linking utilities."""

from typing import Optional

import pandas as pd

from ..connection.wrds_client import WRDSClient
from ..connection.cache_manager import CacheManager


class CRSPCompustatLinker:
    """Handle CRSP-Compustat linking using the CCM link table."""

    LINK_QUERY = """
    SELECT gvkey, lpermno AS permno, lpermco AS permco,
           linktype, linkprim, linkdt, linkenddt
    FROM crsp.ccmxpf_linktable
    WHERE linktype IN ('LC', 'LU')
      AND linkprim IN ('P', 'C')
    """

    def __init__(
        self,
        client: Optional[WRDSClient] = None,
        cache: Optional[CacheManager] = None,
    ):
        self.client = client or WRDSClient()
        self.cache = cache or CacheManager()
        self._link_table: Optional[pd.DataFrame] = None

    def get_link_table(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Load the CRSP-Compustat link table.

        Returns:
            DataFrame with gvkey-permno mappings and valid date ranges
        """
        cache_key = "ccm_link_table"

        def fetch():
            df = self.client.raw_sql(self.LINK_QUERY)
            return self._process_link_table(df)

        self._link_table = self.cache.get_or_fetch(cache_key, fetch, force_refresh)
        return self._link_table

    def _process_link_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process the raw link table."""
        df = df.copy()

        # Convert dates
        df["linkdt"] = pd.to_datetime(df["linkdt"])
        df["linkenddt"] = pd.to_datetime(df["linkenddt"])

        # Fill missing end dates with far future date
        df["linkenddt"] = df["linkenddt"].fillna(pd.Timestamp("2099-12-31"))

        # Sort by link priority (P before C, LC before LU)
        df["linkprim_sort"] = df["linkprim"].map({"P": 0, "C": 1})
        df["linktype_sort"] = df["linktype"].map({"LC": 0, "LU": 1})
        df = df.sort_values(["gvkey", "linkprim_sort", "linktype_sort", "linkdt"])

        return df

    def link_crsp_to_compustat(
        self,
        crsp_df: pd.DataFrame,
        date_col: str = "mthcaldt",
    ) -> pd.DataFrame:
        """
        Add gvkey to CRSP data based on permno and date.

        Args:
            crsp_df: CRSP DataFrame with permno column
            date_col: Name of the date column in crsp_df

        Returns:
            CRSP DataFrame with gvkey column added
        """
        link = self.get_link_table()

        # Merge on permno
        merged = crsp_df.merge(
            link[["gvkey", "permno", "linkdt", "linkenddt"]],
            on="permno",
            how="left",
        )

        # Filter to valid link dates
        merged = merged[
            (merged[date_col] >= merged["linkdt"])
            & (merged[date_col] <= merged["linkenddt"])
        ]

        # Drop link date columns and duplicates
        merged = merged.drop(columns=["linkdt", "linkenddt"])
        merged = merged.drop_duplicates(subset=["permno", date_col])

        return merged

    def link_compustat_to_crsp(
        self,
        compustat_df: pd.DataFrame,
        date_col: str = "datadate",
    ) -> pd.DataFrame:
        """
        Add permno to Compustat data based on gvkey and date.

        Args:
            compustat_df: Compustat DataFrame with gvkey column
            date_col: Name of the date column in compustat_df

        Returns:
            Compustat DataFrame with permno column added
        """
        link = self.get_link_table()

        # Merge on gvkey
        merged = compustat_df.merge(
            link[["gvkey", "permno", "linkdt", "linkenddt"]],
            on="gvkey",
            how="left",
        )

        # Filter to valid link dates
        merged = merged[
            (merged[date_col] >= merged["linkdt"])
            & (merged[date_col] <= merged["linkenddt"])
        ]

        # Drop link date columns and duplicates
        merged = merged.drop(columns=["linkdt", "linkenddt"])
        merged = merged.drop_duplicates(subset=["gvkey", date_col])

        return merged

    def merge_crsp_compustat(
        self,
        compustat_df: pd.DataFrame,
        crsp_df: pd.DataFrame,
        compustat_date_col: str = "datadate",
        crsp_date_col: str = "mthcaldt",
    ) -> pd.DataFrame:
        """
        Merge Compustat fundamentals with CRSP market data.

        Uses point-in-time logic: matches Compustat fiscal year end
        with CRSP data from 4 months after fiscal year end (to ensure
        data would have been available).

        Args:
            compustat_df: Compustat fundamentals DataFrame
            crsp_df: CRSP monthly data DataFrame
            compustat_date_col: Date column in Compustat data
            crsp_date_col: Date column in CRSP data

        Returns:
            Merged DataFrame with fundamentals and market data
        """
        # Add permno to Compustat
        comp_linked = self.link_compustat_to_crsp(compustat_df, compustat_date_col)

        # For each Compustat record, find CRSP data from ~4 months after fiscal year end
        comp_linked["match_date"] = (
            pd.to_datetime(comp_linked[compustat_date_col]) + pd.DateOffset(months=4)
        )

        # Get month-end for matching
        comp_linked["match_month"] = comp_linked["match_date"].dt.to_period("M")
        crsp_df["crsp_month"] = pd.to_datetime(crsp_df[crsp_date_col]).dt.to_period("M")

        # Merge on permno and month
        merged = comp_linked.merge(
            crsp_df,
            left_on=["permno", "match_month"],
            right_on=["permno", "crsp_month"],
            how="inner",
        )

        # Clean up temporary columns
        merged = merged.drop(columns=["match_date", "match_month", "crsp_month"])

        return merged
