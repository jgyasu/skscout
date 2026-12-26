"""What the LLM is told about the data, and what is kept from it."""

from __future__ import annotations

import warnings
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

MAX_COLUMNS_DESCRIBED = 50


def describe_features(X: Any) -> str:
    """Summarize ``X`` by column names, types and statistics, without any rows."""
    n_rows, n_columns = X.shape
    header = f"{n_rows} rows, {n_columns} feature columns"
    if sparse.issparse(X):
        density = X.nnz / max(n_rows * n_columns, 1)
        return f"{header}, sparse matrix with {density:.2%} non-zero values."

    if isinstance(X, pd.DataFrame):
        addressing = "pandas DataFrame, refer to columns by name"
        frame = X.iloc[:, :MAX_COLUMNS_DESCRIBED]
    else:
        addressing = "numpy array, refer to columns by integer index"
        frame = pd.DataFrame(X[:, :MAX_COLUMNS_DESCRIBED]).infer_objects()

    with warnings.catch_warnings():
        # Infinite values make the statistics meaningless, but not the description.
        warnings.simplefilter("ignore", RuntimeWarning)
        lines = [
            f"- {name!r}: {_describe_column(frame.iloc[:, position])}"
            for position, name in enumerate(frame.columns)
        ]
    if n_columns > len(lines):
        lines.append(f"- and {n_columns - len(lines)} more columns")
    return "\n".join([f"{header} ({addressing}):", *lines])


def _describe_column(column: pd.Series) -> str:
    """Summarize one column by its type, missing values and statistics."""
    parts = [str(column.dtype), f"{column.isna().mean():.1%} missing"]
    if _is_numeric(column):
        parts.append(
            f"mean {column.mean():.4g}, std {column.std():.4g}, "
            f"min {column.min():.4g}, max {column.max():.4g}"
        )
    else:
        # Cells may be unhashable, for example lists.
        parts.append(f"{column.dropna().astype(str).nunique()} distinct values")
    return ", ".join(parts)


def _is_numeric(column: pd.Series) -> bool:
    """Whether a column holds numbers. Booleans do not count."""
    is_bool = pd.api.types.is_bool_dtype(column)
    return pd.api.types.is_numeric_dtype(column) and not is_bool


class ValueMask:
    """Hides values of the dataset in error messages.

    Error messages of estimators may quote data, as in "could not convert string to
    float: 'Jane Doe'". Quoted strings that occur as a value in the data are replaced.
    Numbers are not masked.
    """

    def __init__(self, X: Any, y: Any) -> None:
        """Keep the data. Its values are only collected once there is text to mask."""
        self._X = X
        self._y = y

    @cached_property
    def _values(self) -> frozenset[str]:
        """The distinct text values in the data, as they look in an error message."""
        if sparse.issparse(self._X):
            columns = []
        else:
            frame = pd.DataFrame(self._X)
            columns = [frame.iloc[:, i] for i in range(frame.shape[1])]
        columns.append(pd.Series(np.asarray(self._y)))
        return frozenset(
            # Without the quotes, this is how the value looks in an error message.
            repr(str(value))[1:-1]
            for column in columns
            if not pd.api.types.is_numeric_dtype(column)
            for value in column.dropna()
            if isinstance(value, str)
        )

    def __call__(self, text: str, keep: str = "") -> str:
        """Mask ``text``, except for values that are part of ``keep``."""
        for value in self._values:
            if value and value in text and value not in keep:
                for quote in "'\"":
                    text = text.replace(f"{quote}{value}{quote}", "<masked value>")
        return text
