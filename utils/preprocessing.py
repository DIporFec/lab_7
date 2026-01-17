import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_weather_daily_series(xlsx_path: str) -> pd.Series:
    df = pd.read_excel(xlsx_path)
    df["Datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str))
    df = df.set_index("Datetime").sort_index()
    series = df["Temperature"].resample("D").mean().dropna()
    series.name = "DailyTemperature"
    return series


def train_val_test_split(series: pd.Series, train_ratio=0.7, val_ratio=0.15):
    n = len(series)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = series.iloc[:n_train]
    val = series.iloc[n_train:n_train+n_val]
    test = series.iloc[n_train+n_val:]
    return train, val, test


def make_supervised(series: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i-lookback:i])
        y.append(series[i])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


class SeriesScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, series_1d: np.ndarray):
        self.scaler.fit(series_1d.reshape(-1, 1))
        return self

    def transform(self, series_1d: np.ndarray) -> np.ndarray:
        return self.scaler.transform(series_1d.reshape(-1, 1)).reshape(-1)

    def inverse_transform(self, series_1d: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(series_1d.reshape(-1, 1)).reshape(-1)
