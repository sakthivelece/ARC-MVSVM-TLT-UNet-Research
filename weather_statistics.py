import argparse
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import mean_squared_error
from config import WEATHER_FILE,WEATHER_FEATURES,WEATHER_TARGETS,LOOKBACK,HORIZON
from weather_data import load_weather,chronological_windows
from common import save_csv

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default=WEATHER_FILE); p.add_argument("--runs",type=int,default=5); a=p.parse_args()
    df=load_weather(a.data)
    # Reports data summaries and chronological split/window counts, not model scores.
    Xtr,Ytr,Xte,Yte_s,Yte,sc,ts,split=chronological_windows(df)
    rows=[]
    for c in WEATHER_FEATURES:
        rows.append({"Variable":c,"Mean":df[c].mean(),"SD":df[c].std(),
                     "Minimum":df[c].min(),"Maximum":df[c].max()})
    save_csv(pd.DataFrame(rows),"weather_descriptive_statistics.csv")
    save_csv(pd.DataFrame([{"Records":len(df),"Train_records":split,
       "Test_records":len(df)-split,"Train_windows":len(Xtr),
       "Test_windows":len(Xte),"Lookback_hours":LOOKBACK,
       "Forecast_horizon_hours":HORIZON}]),"weather_dataset_configuration.csv")
    print("For a valid paired DM test or repeated-run test, provide per-time-step loss arrays from each model.")
if __name__=="__main__": main()
