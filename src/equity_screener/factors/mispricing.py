"""Mispricing signal calculations: coverage, insider, revisions, short interest."""

import pandas as pd
import numpy as np

from .base import BaseFactor


class AnalystCoverage(BaseFactor):
    """
    Low analyst coverage signal.

    Lower coverage is better (less followed = more potential for mispricing).

    Uses analyst count from IBES.
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="lower_is_better")

    @property
    def name(self) -> str:
        return "analyst_coverage"

    @property
    def required_columns(self) -> list[str]:
        return ["analyst_count"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        return df["analyst_count"].fillna(0)


class LowCoverageFlag(BaseFactor):
    """
    Binary flag for low analyst coverage (<5 analysts).

    1 = Low coverage (potentially mispriced)
    0 = Normal coverage
    """

    def __init__(self):
        super().__init__(winsorize_pct=0, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "low_coverage_flag"

    @property
    def required_columns(self) -> list[str]:
        return ["analyst_count"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        return (df["analyst_count"].fillna(0) < 5).astype(int)


class InsiderBuying(BaseFactor):
    """
    Net insider buying signal.

    Higher is better (insiders buying = bullish signal).

    Uses insider transaction data from TFN.
    """

    def __init__(self):
        super().__init__(winsorize_pct=0, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "insider_signal"

    @property
    def required_columns(self) -> list[str]:
        return ["insider_signal"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        return df["insider_signal"].fillna(0)


class EstimateRevisions(BaseFactor):
    """
    Analyst estimate revision momentum.

    Higher is better (upward revisions = positive signal).

    Uses estimate changes from IBES.
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "estimate_revision"

    @property
    def required_columns(self) -> list[str]:
        return ["estimate_revision"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        return df["estimate_revision"].fillna(0)


class PriceEstimateDivergence(BaseFactor):
    """
    Divergence between price momentum and estimate revisions.

    Identifies stocks where fundamentals (estimates) are improving
    but price hasn't caught up (or vice versa).

    Positive = Estimates up, price down (potential opportunity)
    Negative = Estimates down, price up (potential risk)
    """

    def __init__(self, winsorize_pct: float = 0.01):
        super().__init__(winsorize_pct=winsorize_pct, direction="higher_is_better")

    @property
    def name(self) -> str:
        return "price_estimate_divergence"

    @property
    def required_columns(self) -> list[str]:
        return ["estimate_revision", "momentum"]

    def calculate(self, df: pd.DataFrame) -> pd.Series:
        # Standardize both measures
        est_std = (df["estimate_revision"] - df["estimate_revision"].mean()) / df["estimate_revision"].std()
        mom_std = (df["momentum"] - df["momentum"].mean()) / df["momentum"].std()

        # Divergence = estimate direction minus price direction
        # Positive when estimates improving but price lagging
        return est_std - mom_std


class MispricingFactors:
    """Composite class to calculate all mispricing signals."""

    def __init__(self, winsorize_pct: float = 0.01):
        self.coverage = AnalystCoverage(winsorize_pct)
        self.low_coverage = LowCoverageFlag()
        self.insider = InsiderBuying()
        self.revisions = EstimateRevisions(winsorize_pct)
        self.divergence = PriceEstimateDivergence(winsorize_pct)

        self.factors = [
            self.coverage,
            self.low_coverage,
            self.insider,
            self.revisions,
            self.divergence,
        ]

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all mispricing factors.

        Args:
            df: DataFrame with required data (IBES coverage, insider, etc.)

        Returns:
            DataFrame with all mispricing factors and their ranks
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

        # Calculate composite mispricing rank
        # Weight the components differently
        weights = {
            "low_coverage_flag_rank": 0.25,
            "insider_signal_rank": 0.30,
            "estimate_revision_rank": 0.25,
            "price_estimate_divergence_rank": 0.20,
        }

        weighted_sum = pd.Series(0, index=result.index, dtype=float)
        total_weight = 0

        for col, weight in weights.items():
            if col in result.columns:
                weighted_sum += result[col].fillna(50) * weight
                total_weight += weight

        if total_weight > 0:
            result["mispricing_rank"] = weighted_sum / total_weight
        else:
            result["mispricing_rank"] = np.nan

        return result
