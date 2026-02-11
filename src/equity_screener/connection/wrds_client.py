"""WRDS connection singleton with automatic credential management."""

import os
from typing import Optional

import pandas as pd
import wrds
from dotenv import load_dotenv


class WRDSClient:
    """Singleton WRDS database connection manager."""

    _instance: Optional["WRDSClient"] = None
    _connection: Optional[wrds.Connection] = None

    def __new__(cls) -> "WRDSClient":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._connection is None:
            self._connect()

    def _connect(self) -> None:
        """Establish connection to WRDS using environment credentials."""
        load_dotenv()

        username = os.getenv("WRDS_USER")
        password = os.getenv("WRDS_PASSWORD")

        if not username:
            raise ValueError(
                "WRDS_USER not found in environment. "
                "Create a .env file with your credentials."
            )

        # wrds library uses WRDS_USERNAME env var internally
        os.environ["WRDS_USERNAME"] = username
        if password:
            os.environ["WRDS_PASSWORD"] = password

        # Pass both username and password to avoid interactive prompts
        self._connection = wrds.Connection(
            wrds_username=username,
            wrds_password=password
        )

    @property
    def connection(self) -> wrds.Connection:
        """Get the active WRDS connection, reconnecting if necessary."""
        if self._connection is None:
            self._connect()
        return self._connection

    def _rollback(self) -> None:
        """Rollback any pending transaction to restore connection to a usable state."""
        try:
            if self._connection is not None:
                self._connection.connection.rollback()
        except Exception:
            # Connection is truly broken — force reconnect
            self._connection = None
            self._connect()

    def raw_sql(self, query: str, params: Optional[dict] = None) -> pd.DataFrame:
        """Execute raw SQL query and return results as DataFrame."""
        try:
            return self.connection.raw_sql(query, params=params)
        except Exception:
            self._rollback()
            raise

    def get_table(
        self,
        library: str,
        table: str,
        columns: Optional[list[str]] = None,
        obs: int = -1,
        date_cols: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Fetch entire table or specified columns."""
        try:
            return self.connection.get_table(
                library=library,
                table=table,
                columns=columns,
                obs=obs,
                date_cols=date_cols,
            )
        except Exception:
            self._rollback()
            raise

    def close(self) -> None:
        """Close the WRDS connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            WRDSClient._instance = None

    def __enter__(self) -> "WRDSClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
