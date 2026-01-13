"""
Unit tests for modeling pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

from src.modeling import build_pipeline


def test_build_pipeline():
    pipeline = build_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert 'preprocessor' in pipeline.named_steps
    assert 'model' in pipeline.named_steps


def test_pipeline_fit_predict():
    mock_df = pd.DataFrame({
        'hour': [19, 20],
        'holiday': [0, 0],
        'weather': [1.0, 1.0],
        'temp': [3.28, 2.34],
        'temp_felt': [1.0, -0.85],
        'humidity': [0.38, 0.47],
        'windspeed': [7.0, 11.0],
        'co': [2.9, 2.9],
        'year': [2016, 2016],
        'month': [1, 1],
        'day': [6, 6],
        'weekday': [2, 2],
        'is_weekend': [0, 0],
        'season': [1, 1],
        'hour_sin': [np.sin(2 * np.pi * 19 / 24), np.sin(2 * np.pi * 20 / 24)],
        'hour_cos': [np.cos(2 * np.pi * 19 / 24), np.cos(2 * np.pi * 20 / 24)],
        'type_ab': [132, 89]
    })
    
    features = [
        'hour', 'holiday', 'weather', 'temp', 'temp_felt', 'humidity',
        'windspeed', 'co', 'year', 'month', 'day', 'weekday',
        'is_weekend', 'season', 'hour_sin', 'hour_cos'
    ]
    
    X = mock_df[features]
    y = mock_df['type_ab']
    
    pipeline = build_pipeline()
    pipeline.fit(X, y)
    preds = pipeline.predict(X)
    
    assert len(preds) == 2
    assert all(preds >= 0)