"""The dataset description must inform the LLM without giving away the data."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from skautoresearch.utils._dataset import (
    MAX_COLUMNS_DESCRIBED,
    ValueMask,
    describe_features,
)

FRAME = pd.DataFrame(
    {"age": [20.0, np.nan, 40.0, 60.0], "name": ["Jane", "O'Brien", "Jane", None]}
)


def test_description_has_names_types_and_statistics_but_no_strings():
    text = describe_features(FRAME)
    assert "4 rows, 2 feature columns" in text
    assert "'age': float64, 25.0% missing, mean 40" in text
    assert "'name'" in text
    assert "2 distinct values" in text
    assert "Jane" not in text
    assert "Brien" not in text


def test_wide_data_is_cut_off():
    X = np.zeros((3, MAX_COLUMNS_DESCRIBED + 7))
    text = describe_features(X)
    assert "7 more columns" in text
    assert text.count("\n- ") == MAX_COLUMNS_DESCRIBED + 1


def test_sparse_data_is_not_densified():
    # Dense, this would take 80 TB.
    X = sparse.csr_matrix(([1.0], ([0], [0])), shape=(10_000_000, 1_000_000))
    assert "sparse" in describe_features(X)


@pytest.mark.parametrize(
    ("error", "secret"),
    [
        ("could not convert string to float: 'Jane'", "Jane"),
        ('could not convert string to float: "O\'Brien"', "Brien"),
        ("Found unknown categories ['Jane'] in column 0", "Jane"),
        ("y contains previously unseen labels: 'sick'", "sick"),
    ],
)
def test_values_are_masked(error, secret):
    masked = ValueMask(FRAME, np.array(["sick", "healthy"]))(error)
    assert secret not in masked
    assert "<masked value>" in masked


def test_what_the_llm_wrote_itself_is_not_masked():
    mask = ValueMask(pd.DataFrame({"grade": ["C", "D"]}), np.array([0, 1]))
    error = "The 'C' parameter of SVC must be a float. Got 'D' instead."
    assert mask(error, "SVC(C=-1)") == error.replace("'D'", "<masked value>")
