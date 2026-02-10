"""Abstract base class for factor calculations."""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd


class BaseFactor(ABC):
    """Base class for all factor calculations."""

    def __init__(
        self,
        winsorize_pct: float = 0.01,
        direction: str = "higher_is_better",
    ):
        """
        Initialize factor.

        Args:
            winsorize_pct: Percentile for winsorization (default 1%)
            direction: "higher_is_better" or "lower_is_better"
        """
        self.winsorize_pct = winsorize_pct
        self.direction = direction

    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate the factor values.

        Args:
            df: DataFrame with required input columns

        Returns:
            Series with factor values indexed by company identifier
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the factor name."""
        pass

    @property
    @abstractmethod
    def required_columns(self) -> list[str]:
        """Return list of required DataFrame columns."""
        pass

    def validate_inputs(self, df: pd.DataFrame) -> None:
        """Check that required columns are present."""
        missing = set(self.required_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns for {self.name}: {missing}")

    def winsorize(self, series: pd.Series) -> pd.Series:
        """
        Winsorize extreme values to reduce outlier impact.

        Args:
            series: Raw factor values

        Returns:
            Winsorized series
        """
        if self.winsorize_pct <= 0:
            return series

        lower = series.quantile(self.winsorize_pct)
        upper = series.quantile(1 - self.winsorize_pct)
        return series.clip(lower=lower, upper=upper)

    def rank(
        self,
        series: pd.Series,
        ascending: Optional[bool] = None,
    ) -> pd.Series:
        """
        Convert factor values to percentile ranks (0-100).

        Args:
            series: Factor values
            ascending: If None, determined by self.direction

        Returns:
            Percentile ranks (0-100 scale)
        """
        if ascending is None:
            ascending = self.direction == "lower_is_better"

        return series.rank(ascending=ascending, pct=True) * 100

    def calculate_and_rank(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate factor values, winsorize, and rank.

        Returns DataFrame with columns:
        - {name}: Raw factor value
        - {name}_rank: Percentile rank (0-100)
        """
        self.validate_inputs(df)

        values = self.calculate(df)
        values_winsorized = self.winsorize(values)
        ranks = self.rank(values_winsorized)

        result = pd.DataFrame({
            self.name: values,
            f"{self.name}_rank": ranks,
        })

        return result


def safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
    fill_value: float = np.nan,
) -> pd.Series:
    """
    Safely divide two series, handling zeros and infinities.

    Args:
        numerator: Numerator series
        denominator: Denominator series
        fill_value: Value to use for invalid results

    Returns:
        Division result with invalid values replaced
    """
    result = numerator / denominator
    result = result.replace([np.inf, -np.inf], fill_value)
    return result
