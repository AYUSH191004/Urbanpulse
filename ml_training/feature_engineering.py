import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import json
import logging

logger = logging.getLogger(__name__)

class TrainingFeatureEngineering:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.feature_names = None

    def create_training_features(self, df):
        df = df.copy()
        df['average_speed_lag_1'] = df['average_speed'].shift(1)
        df['pm25_lag_1'] = df['pm25'].shift(1)
        df['is_peak_hour'] = ((df['hour'] >= 6) & (df['hour'] <= 10)).astype(int)
        df.dropna(inplace=True)
        feature_cols = ['average_speed_lag_1', 'pm25_lag_1', 'is_peak_hour']
        X = df[feature_cols].copy()
        y_speed = df['average_speed'].copy()
        y_aqi = df['pm25'].copy()
        self.feature_names = feature_cols
        return X, y_speed, y_aqi, feature_cols

    def fit_scaler(self, X):
        self.scaler.fit(X)

    def transform_features(self, X):
        return self.scaler.transform(X)

    def save_scaler(self, path='models/scaler.pkl'):
        joblib.dump(self.scaler, path)
