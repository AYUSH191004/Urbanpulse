import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
import logging
import numpy as np

logger = logging.getLogger(__name__)

class LightGBMTrainer:
    def __init__(self):
        self.traffic_model = None
        self.aqi_model = None

    def train_traffic_model(self, X_train, y_train, X_test, y_test):
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        params = {'objective': 'regression', 'metric': 'mae', 'verbose': -1}
        self.traffic_model = lgb.train(params, train_data, num_boost_round=50, valid_sets=[test_data])
        y_pred = self.traffic_model.predict(X_test)
        logger.info(f"Traffic MAE: {mean_absolute_error(y_test, y_pred):.3f}")
        return self.traffic_model

    def train_aqi_model(self, X_train, y_train, X_test, y_test):
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        params = {'objective': 'regression', 'metric': 'mae', 'verbose': -1}
        self.aqi_model = lgb.train(params, train_data, num_boost_round=50, valid_sets=[test_data])
        y_pred = self.aqi_model.predict(X_test)
        logger.info(f"AQI MAE: {mean_absolute_error(y_test, y_pred):.3f}")
        return self.aqi_model

    def save_models(self):
        if self.traffic_model:
            joblib.dump(self.traffic_model, 'models/traffic_lightgbm.pkl')
        if self.aqi_model:
            joblib.dump(self.aqi_model, 'models/aqi_lightgbm.pkl')
