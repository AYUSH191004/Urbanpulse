import joblib
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_saved_models():
    traffic_model = joblib.load('models/traffic_lightgbm.pkl')
    aqi_model = joblib.load('models/aqi_lightgbm.pkl')
    test_features = np.random.rand(1, 3)
    logger.info(f"Traffic pred: {traffic_model.predict(test_features)}")
    logger.info(f"AQI pred: {aqi_model.predict(test_features)}")

if __name__ == "__main__":
    test_saved_models()
