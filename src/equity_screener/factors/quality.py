"""Quality factor calculations: ROIC, GP/Assets, Accruals, Piotroski F-Score."""

import pandas as pd
import numpy as np

from .base import BaseFactor, safe_divide


class ROIC(BaseFactor):
    """
    Return on Invested Capital.

    Higher is better (more efficient use of capital).

    ROIC = NOPAT / Invested Capital
    NOPAT = Operating Income * (1 - tax rate)
    Invested Capital = Total Debt + Equity - Cash
    """

    def __init__(self, winsorize_pct: float = 0.01, tax_rate: float = 0.25):
        super().__init__(winsorize_pct=winsorize_pct, direction="higher_is_better")
        self.tax_rate = tax_rate

    @property
    def name(self) -> str:
        return "roic"

    @property
    def required_columns(self) -> list[str]:
        return ["oiadp", "dltt", "dlc", "seq", "che"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        nopat = df["oiadp"] * (1 - self.tax_rate)
        invested_capital = df["dltt"] + df["dlc"] + df["seq"] - df["che"]

        # Only calculate for positive invested capital
        result = safe_divide(nopat, invested_capital)
        result = result.where(invested_capital > 0, np.nan)

        return result


class GrossProfitToAssets(BaseFactor):
    """
    Gross Profit to Total Assets (Novy-Marx quality measure).

    Higher is better (more gross profit per dollar of assets).

    GP/Assets = (Sales - COGS) / Total Assets
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "gp_assets"

    @property
    def required_columns(self) -> list[str]:
        return ["sale", "cogs", "at"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        gross_profit = df["sale"] - df["cogs"].fillna(0)
        return safe_divide(gross_profit, df["at"])


class Accruals(BaseFactor):
    """
    Accruals quality measure.

    Lower is better (less earnings from accruals = higher quality).

    Accruals = (Change in Working Capital - Depreciation) / Total Assets
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="lower_is_better")

    @property
    def name(self) -> str:
        return "accruals"

    @property
    def required_columns(self) -> list[str]:
        return ["working_capital", "working_capital_prior", "dp", "at"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        # Change in working capital
        delta_wc = df["working_capital"] - df["working_capital_prior"].fillna(df["working_capital"])

        # Accruals ratio
        accruals = delta_wc - df["dp"]
        return safe_divide(accruals, df["at"])


class PiotroskiFScore(BaseFactor):
    """
    Piotroski F-Score (9-point composite quality score).

    Higher is better (more quality signals).

    Components:
    Profitability (4 points):
    1. ROA > 0
    2. CFO > 0
    3. Delta ROA > 0
    4. CFO > Net Income (accrual quality)

    Leverage/Liquidity (3 points):
    5. Delta Long-term Debt < 0
    6. Delta Current Ratio > 0
    7. No equity dilution (shares outstanding didn't increase)

    Operating Efficiency (2 points):
    8. Delta Gross Margin > 0
    9. Delta Asset Turnover > 0
    """

    def __init__(self):
        # No winsorization for discrete score
        super().__init__(winsorize_pct=0, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "f_score"

    @property
    def required_columns(self) -> list[str]:
        return [
            "ni", "at", "at_prior",
            "oancf",
            "ni_prior",
            "dltt", "dltt_prior",
            "act", "lct", "act_prior", "lct_prior",
            "csho", "csho_prior",
            "sale", "cogs", "sale_prior", "cogs_prior",
        ]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        # Initialize score
        score = pd.Series(0, index=df.index)

        # --- Profitability ---
        # 1. ROA > 0
        roa = safe_divide(df["ni"], df["at"])
        score += (roa > 0).astype(int)

        # 2. CFO > 0
        score += (df["oancf"] > 0).astype(int)

        # 3. Delta ROA > 0
        roa_prior = safe_divide(df["ni_prior"], df["at_prior"])
        score += (roa > roa_prior).astype(int)

        # 4. CFO > Net Income (quality of earnings)
        score += (df["oancf"] > df["ni"]).astype(int)

        # --- Leverage/Liquidity ---
        # 5. Delta Long-term Debt < 0 (paying down debt)
        delta_debt = df["dltt"] - df["dltt_prior"].fillna(df["dltt"])
        score += (delta_debt < 0).astype(int)

        # 6. Delta Current Ratio > 0
        current_ratio = safe_divide(df["act"], df["lct"])
        current_ratio_prior = safe_divide(df["act_prior"], df["lct_prior"])
        score += (current_ratio > current_ratio_prior).astype(int)

        # 7. No equity dilution
        delta_shares = df["csho"] - df["csho_prior"].fillna(df["csho"])
        score += (delta_shares <= 0).astype(int)

        # --- Operating Efficiency ---
        # 8. Delta Gross Margin > 0
        gm = safe_divide(df["sale"] - df["cogs"].fillna(0), df["sale"])
        gm_prior = safe_divide(df["sale_prior"] - df["cogs_prior"].fillna(0), df["sale_prior"])
        score += (gm > gm_prior).astype(int)

        # 9. Delta Asset Turnover > 0
        turnover = safe_divide(df["sale"], df["at"])
        turnover_prior = safe_divide(df["sale_prior"], df["at_prior"])
        score += (turnover > turnover_prior).astype(int)

        return score


class QualityFactors:
    """Composite class to calculate all quality factors."""

    def __init__(self, winsorize_pct: float = 0.01):
        self.roic = ROIC(winsorize_pct)
        self.gp_assets = GrossProfitToAssets(winsorize_pct)
        self.accruals = Accruals(winsorize_pct)
        self.f_score = PiotroskiFScore()

        self.factors = [self.roic, self.gp_assets, self.accruals, self.f_score]

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all quality factors.

        Args:
            df: DataFrame with required fundamental data (including prior year)

        Returns:
            DataFrame with all quality factors and their ranks
        """
        result = df[[]].copy()

        for factor in self.factors:
            try:
                factor_df = factor.calculate_and_rank(df)
                result = pd.concat([result, factor_df], axis=1)
            except ValueError as e:
                # Missing columns - skip this factor
                print(f"Warning: Skipping {factor.name} due to missing data: {e}")
                continue

        # Calculate composite quality rank
        rank_cols = [col for col in result.columns if col.endswith("_rank")]
        if rank_cols:
            result["quality_rank"] = result[rank_cols].mean(axis=1)
        else:
            result["quality_rank"] = np.nan

        return result
