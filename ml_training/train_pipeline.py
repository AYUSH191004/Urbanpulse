import numpy as np
import logging
from data_loader import DataLoader
from feature_engineering import TrainingFeatureEngineering
from model_training import LightGBMTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    df = DataLoader.generate_synthetic_training_data()
    df = DataLoader.validate_data(df)
    feature_eng = TrainingFeatureEngineering()
    X, y_speed, y_aqi, _ = feature_eng.create_training_features(df)
    feature_eng.fit_scaler(X)
    X_scaled = feature_eng.transform_features(X)
    split = int(0.8 * len(X_scaled))
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_speed_train, y_speed_test = y_speed[:split], y_speed[split:]
    y_aqi_train, y_aqi_test = y_aqi[:split], y_aqi[split:]
    trainer = LightGBMTrainer()
    trainer.train_traffic_model(X_train, y_speed_train, X_test, y_speed_test)
    trainer.train_aqi_model(X_train, y_aqi_train, X_test, y_aqi_test)
    trainer.save_models()

if __name__ == "__main__":
    main()
