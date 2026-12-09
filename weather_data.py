import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import WEATHER_FEATURES, WEATHER_TARGETS, WEATHER_TIME, LOOKBACK, HORIZON

def load_weather(path):
    df=pd.read_csv(path)
    required=[WEATHER_TIME]+WEATHER_FEATURES
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Missing weather columns: {missing}")
    df[WEATHER_TIME]=pd.to_datetime(df[WEATHER_TIME],errors="coerce")
    if df[WEATHER_TIME].isna().any(): raise ValueError("Timestamp parsing failed.")
    df=df.sort_values(WEATHER_TIME).drop_duplicates(WEATHER_TIME).reset_index(drop=True)
    for c in WEATHER_FEATURES: df[c]=pd.to_numeric(df[c],errors="coerce")
    # Causal forward fill only; initial missing values use training-independent
    # earliest available value only when required.
    df[WEATHER_FEATURES]=df[WEATHER_FEATURES].ffill().bfill()
    if df[WEATHER_FEATURES].isna().any().any(): raise ValueError("Weather features still contain missing values.")
    return df

def chronological_windows(df, lookback=LOOKBACK, horizon=HORIZON, train_ratio=.70):
    n=len(df); split=int(n*train_ratio)
    raw=df[WEATHER_FEATURES].to_numpy(dtype="float32")
    targets=df[WEATHER_TARGETS].to_numpy(dtype="float32")
    scaler=StandardScaler().fit(raw[:split])
    x=scaler.transform(raw).astype("float32")
    # Only retain windows whose full input and target lie on one side of split.
    Xtr=[]; Ytr=[]; Xte=[]; Yte=[]
    for end in range(lookback, n-horizon+1):
        start=end-lookback
        target_end=end+horizon
        if target_end<=split:
            Xtr.append(x[start:end]); Ytr.append(targets[end:target_end])
        elif start>=split:
            Xte.append(x[start:end]); Yte.append(targets[end:target_end])
    if not Xtr or not Xte: raise ValueError("Not enough data for chronological windows.")
    # Target scaling uses training target observations only.
    target_scaler=StandardScaler().fit(targets[:split])
    Ytr=target_scaler.transform(np.asarray(Ytr).reshape(-1,3)).reshape(-1,horizon,3)
    Yte_scaled=target_scaler.transform(np.asarray(Yte).reshape(-1,3)).reshape(-1,horizon,3)
    return (np.asarray(Xtr),Ytr,np.asarray(Xte),Yte_scaled,
            np.asarray(Yte),scaler,target_scaler,split)
