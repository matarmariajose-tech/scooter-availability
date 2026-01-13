"""
Unit tests for data loading, cleaning, and feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.data import TempNormalizer, COCleaner, engineer_features, load_and_clean_data


@pytest.fixture
def mock_df():
    return pd.DataFrame({
        'date': ['2016-01-06'],
        'hour': [19],
        'holiday': [0],
        'weather': [1.0],
        'temp': [276.43],
        'temp_felt': [274.15],
        'humidity': [0.38],
        'windspeed': [7.0],
        'co': ['2,9'],
        'type_a': [5.0],
        'type_b': [127.0],
        'type_ab': [132.0]
    })


def test_temp_normalizer(mock_df):
    transformer = TempNormalizer()
    transformed = transformer.transform(mock_df.copy())
    assert np.isclose(transformed['temp'].iloc[0], 3.28, atol=0.01)
    assert np.isclose(transformed['temp_felt'].iloc[0], 1.0, atol=0.01)


def test_co_cleaner(mock_df):
    transformer = COCleaner()
    transformed = transformer.transform(mock_df.copy())
    assert transformed['co'].iloc[0] == 2.9


def test_engineer_features(mock_df):
    df = engineer_features(mock_df.copy())
    assert df['year'].iloc[0] == 2016
    assert df['month'].iloc[0] == 1
    assert df['weekday'].iloc[0] == 2
    assert df['is_weekend'].iloc[0] == 0
    assert df['season'].iloc[0] == 1
    assert np.isclose(df['hour_sin'].iloc[0], np.sin(2 * np.pi * 19 / 24), atol=0.01)


def test_load_and_clean_data(tmp_path, mock_df):
    csv_path = tmp_path / "test_valid.csv"
    mock_df.to_csv(csv_path, index_label='index')
    
    df = load_and_clean_data(csv_path)
    assert len(df) == 1
    assert df['type_ab'].iloc[0] == 132.0
    assert df['windspeed'].iloc[0] >= 0
    assert df['weather'].dtype.name == 'category'


def test_load_and_clean_data_invalid_target(tmp_path, mock_df):
    invalid_df = mock_df.copy()
    invalid_df['type_ab'] = -10
    
    csv_path = tmp_path / "test_invalid.csv"
    invalid_df.to_csv(csv_path, index_label='index')
    
    df = load_and_clean_data(csv_path)
    assert len(df) == 0