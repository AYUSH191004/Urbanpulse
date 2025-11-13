import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    @staticmethod
    def generate_synthetic_training_data(n_samples=1000, random_state=42):
        np.random.seed(random_state)
        end_date = datetime.now()
        start_date = end_date - timedelta(hours=n_samples)
        timestamps = pd.date_range(start=start_date, end=end_date, freq='H')
        data = []
        for ts in timestamps:
            hour = ts.hour
            speed = np.clip(40 + np.random.normal(0, 5), 5, 120)
            pm25 = np.clip(35 + np.random.normal(0, 10), 5, 500)
            pm10 = np.clip(pm25 + np.random.normal(0, 5), 10, 500)
            data.append({
                'timestamp': ts, 'hour': hour, 'average_speed': speed,
                'pm25': pm25, 'pm10': pm10
            })
        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        logger.info(f"✅ Generated {len(df)} samples")
        return df

    @staticmethod
    def validate_data(df):
        logger.info("Validating data quality...")
        if df.isnull().sum().sum() > 0:
            logger.warning("⚠️ Found NaN values.")
        return df
