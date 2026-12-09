import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
from config import SOIL_FILE, SOIL_FEATURES, SEED
from soil_model import load_soil
from common import save_csv

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default=SOIL_FILE)
    p.add_argument("--model",default="ARC_MVSVM_model.joblib")
    p.add_argument("--baseline-predictions",required=True,
      help="CSV containing y_true and y_pred for a baseline on the same held-out rows.")
    a=p.parse_args()
    _,X,y=load_soil(a.data)
    _,Xte,_,yte=train_test_split(X,y,test_size=.30,random_state=SEED,stratify=y)
    proposed=joblib.load(a.model)["model"].predict(Xte)
    base=pd.read_csv(a.baseline_predictions)["y_pred"].to_numpy()
    if len(base)!=len(yte): raise ValueError("Baseline predictions must match the same test rows/order.")
    b=((proposed==yte)&(base!=yte)).sum()
    c=((proposed!=yte)&(base==yte)).sum()
    result=mcnemar([[0,b],[c,0]],exact=False,correction=True)
    save_csv(pd.DataFrame([{"b":b,"c":c,"statistic":result.statistic,
       "p_value":result.pvalue,"significant_0.05":result.pvalue<.05}]),
       "soil_mcnemar_test.csv")
if __name__=="__main__": main()
