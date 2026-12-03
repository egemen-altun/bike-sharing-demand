import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

train = pd.read_csv("data/train.csv", parse_dates=["datetime"])
test = pd.read_csv("data/test.csv", parse_dates=["datetime"])


def add_features(df):
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["month"] = df["datetime"].dt.month
    df["year"] = df["datetime"].dt.year
    df["dayofweek"] = df["datetime"].dt.dayofweek
    return df


train = add_features(train)
test = add_features(test)

features = ["season", "holiday", "workingday", "weather", "temp", "atemp",
            "humidity", "windspeed", "hour", "month", "year", "dayofweek"]
y = np.log1p(train["count"])  # yarisma RMSLE ile olculuyor

# Dogrulama: ilk 19 gun egitim, 17-19. gunler dogrulama gibi, basitce son %20'yi ayirdim
split = int(len(train) * 0.8)
model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(train[features][:split], y[:split])
pred = model.predict(train[features][split:])
rmsle = np.sqrt(mean_squared_error(y[split:], pred))
print("Dogrulama RMSLE:", round(rmsle, 4))

model.fit(train[features], y)
test["count"] = np.expm1(model.predict(test[features])).clip(min=0)
test[["datetime", "count"]].to_csv("submission.csv", index=False)
print("submission.csv yazildi,", len(test), "satir")
