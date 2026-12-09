import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from config import WEATHER_TARGETS
from common import save_csv

def main():
    p=argparse.ArgumentParser(); p.add_argument("--predictions",default="weather_test_predictions.npz"); a=p.parse_args()
    z=np.load(a.predictions); yt=z["y_true"]; yp=z["y_pred"]
    rows=[]
    for j,name in enumerate(WEATHER_TARGETS):
        y=yt[:,:,j].ravel(); p=yp[:,:,j].ravel()
        rows.append({"Variable":name,"R2":r2_score(y,p),
          "RMSE":mean_squared_error(y,p)**.5,"MAE":mean_absolute_error(y,p)})
    save_csv(pd.DataFrame(rows),"weather_forecast_metrics.csv")
    # Per-lead-time results; e.g., the 24th step is not the aggregate 24-step score.
    lead=[]
    for h in range(yt.shape[1]):
        for j,name in enumerate(WEATHER_TARGETS):
            y=yt[:,h,j]; p=yp[:,h,j]
            lead.append({"Lead_hour":h+1,"Variable":name,"R2":r2_score(y,p),
              "RMSE":mean_squared_error(y,p)**.5,"MAE":mean_absolute_error(y,p)})
    save_csv(pd.DataFrame(lead),"weather_metrics_by_lead_hour.csv")
if __name__=="__main__": main()
