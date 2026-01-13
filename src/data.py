import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class TempNormalizer(BaseEstimator, TransformerMixin):
    """Normalizes temp and temp_felt to Celsius based on date."""
    def __init__(self, kelvin_cutoff_date='2016-03-15'):
        self.kelvin_cutoff_date = pd.to_datetime(kelvin_cutoff_date)
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        mask = pd.to_datetime(X_copy['date']) <= self.kelvin_cutoff_date
        for col in ['temp', 'temp_felt']:
            if col in X_copy:
                X_copy.loc[mask, col] -= 273.15
        return X_copy

class COCleaner(BaseEstimator, TransformerMixin):
    """Cleans CO: replace ',' with '.', outliers to NaN."""
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        if 'co' in X_copy.columns:
            X_copy['co'] = X_copy['co'].str.replace(',', '.').astype(float)
            X_copy['co'] = X_copy['co'].replace(-200, np.nan)
        return X_copy

def engineer_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['hour'].astype(str) + ':00')
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.weekday
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    df['season'] = df['month'] % 12 // 3 + 1
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    return df

def load_and_clean_data(file_path='data/scooter.csv'):
    df = pd.read_csv(file_path, index_col=0)
    df = TempNormalizer().transform(df)  # Normalize temps first
    df = COCleaner().transform(df)      # Clean CO
    df = engineer_features(df)          # Features
    
    # Drop invalid target rows
    df = df.dropna(subset=['type_ab'])
    df = df[df['type_ab'] >= 0]
    
    # Clip sensible features
    df['windspeed'] = df['windspeed'].clip(lower=0)
    
    # Weather as categorical
    df['weather'] = df['weather'].astype('category')
    
    return df.sort_values('datetime')