"""Value factor calculations: EV/EBIT, FCF Yield, Earnings Yield."""

import pandas as pd
import numpy as np

from .base import BaseFactor, safe_divide


class EVToEBIT(BaseFactor):
    """
    Enterprise Value to EBIT ratio.

    Lower is better (cheaper valuation).

    EV = Market Cap + Total Debt - Cash
    EBIT = Operating Income (oiadp in Compustat)
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="lower_is_better")

    @property
    def name(self) -> str:
        return "ev_ebit"

    @property
    def required_columns(self) -> list[str]:
        return ["mktcap", "dltt", "dlc", "che", "oiadp"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        # Enterprise Value
        ev = df["mktcap"] + df["dltt"] + df["dlc"] - df["che"]

        # EV/EBIT (only for positive EBIT)
        result = safe_divide(ev, df["oiadp"])

        # Filter out negative EBIT companies (set to NaN)
        result = result.where(df["oiadp"] > 0, np.nan)

        return result


class FCFYield(BaseFactor):
    """
    Free Cash Flow Yield.

    Higher is better (more cash generation per dollar of market cap).

    FCF = Operating Cash Flow - CapEx
    FCF Yield = FCF / Market Cap
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "fcf_yield"

    @property
    def required_columns(self) -> list[str]:
        return ["oancf", "capx", "mktcap"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        fcf = df["oancf"] - df["capx"]
        return safe_divide(fcf, df["mktcap"])


class EarningsYield(BaseFactor):
    """
    Earnings Yield (EBIT/EV).

    Higher is better (more earnings per dollar of enterprise value).

    This is the inverse of EV/EBIT, expressed as a yield.
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "earnings_yield"

    @property
    def required_columns(self) -> list[str]:
        return ["mktcap", "dltt", "dlc", "che", "oiadp"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        # Enterprise Value
        ev = df["mktcap"] + df["dltt"] + df["dlc"] - df["che"]

        # Earnings Yield (only for positive EBIT)
        result = safe_divide(df["oiadp"], ev)

        # Filter out negative EBIT companies
        result = result.where(df["oiadp"] > 0, np.nan)

        return result


class ValueFactors:
    """Composite class to calculate all value factors."""

    def __init__(self, winsorize_pct: float = 0.01):
        self.factors = [
            EVToEBIT(winsorize_pct),
            FCFYield(winsorize_pct),
            EarningsYield(winsorize_pct),
        ]

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all value factors.

        Args:
            df: DataFrame with required fundamental and market data

        Returns:
            DataFrame with all value factors and their ranks
        """
        result = df[[]].copy()  # Empty DataFrame with same index

        for factor in self.factors:
            factor_df = factor.calculate_and_rank(df)
            result = pd.concat([result, factor_df], axis=1)

        # Calculate composite value rank (average of factor ranks)
        rank_cols = [f"{f.name}_rank" for f in self.factors]
        result["value_rank"] = result[rank_cols].mean(axis=1)

        return result
