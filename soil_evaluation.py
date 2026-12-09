import argparse, joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
 recall_score, f1_score, classification_report, roc_auc_score)
from sklearn.model_selection import train_test_split
from config import SOIL_FILE, SOIL_FEATURES, SOIL_LABEL, SEED
from soil_model import load_soil
from common import save_csv

def evaluate(y, pred, prob, name):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"Model":name,"TN":tn,"FP":fp,"FN":fn,"TP":tp,
      "Accuracy":accuracy_score(y,pred),
      "Precision":precision_score(y,pred,zero_division=0),
      "Recall":recall_score(y,pred,zero_division=0),
      "F1":f1_score(y,pred,zero_division=0),
      "ROC_AUC":roc_auc_score(y,prob) if len(np.unique(y))==2 else np.nan}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default=SOIL_FILE)
    p.add_argument("--model",default="ARC_MVSVM_model.joblib")
    a=p.parse_args()
    df,X,y=load_soil(a.data)
    _,Xte,_,yte=train_test_split(X,y,test_size=.30,random_state=SEED,stratify=y)
    obj=joblib.load(a.model); model=obj["model"]
    pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    save_csv(pd.DataFrame([evaluate(yte,pred,prob,"ARC-MVSVM")]),
             "soil_evaluation_table.csv")
    print(classification_report(yte,pred,digits=4))
if __name__=="__main__": main()
