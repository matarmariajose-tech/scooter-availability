"""
Unit tests for EDA function (perform_eda).
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

from src.eda import perform_eda


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'datetime': pd.date_range('2016-01-01', periods=5, freq='H'),
        'hour': [0, 1, 2, 3, 4],
        'type_ab': [10, 20, 30, 40, 50],
        'temp': [5.0, 6.0, 7.0, 8.0, 9.0],
        'weather': [1.0, 2.0, 1.0, 3.0, 2.0]
    })


@patch('matplotlib.pyplot.savefig')
@patch('matplotlib.pyplot.close')
@patch('builtins.print')
def test_perform_eda(mock_print, mock_close, mock_savefig, sample_df):
    perform_eda(sample_df)

    assert mock_savefig.call_count == 5, "Expected 5 plots"

    # Check prints (usamos any_call con strings exactas o parciales)
    mock_print.assert_any_call("Summary Post-Cleaning:")
    mock_print.assert_any_call("Key Insights from EDA:")