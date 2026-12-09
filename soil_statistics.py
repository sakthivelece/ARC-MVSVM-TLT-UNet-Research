import argparse
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from config import SOIL_FILE, SOIL_FEATURES, SOIL_LABEL, SEED
from soil_model import load_soil
from common import save_csv, set_seed

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default=SOIL_FILE); a=p.parse_args()
    set_seed()
    _,X,y=load_soil(a.data)
    cv=StratifiedKFold(n_splits=10,shuffle=True,random_state=SEED)
    models={
      "SVM":make_pipeline(SimpleImputer(strategy="median"),RobustScaler(),SVC(C=10)),
      "Random Forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(n_estimators=300,random_state=SEED)),
      "Extra Trees":make_pipeline(SimpleImputer(strategy="median"),ExtraTreesClassifier(n_estimators=300,random_state=SEED)),
      "HistGradientBoosting":make_pipeline(SimpleImputer(strategy="median"),HistGradientBoostingClassifier(random_state=SEED))
    }
    scores={}
    rows=[]
    for name,est in models.items():
        s=cross_val_score(est,X,y,cv=cv,scoring="accuracy")
        scores[name]=s
        rows.append({"Model":name,"Mean_accuracy":s.mean(),"SD":s.std(ddof=1),
                     "Fold_accuracies":";".join(f"{v:.6f}" for v in s)})
    save_csv(pd.DataFrame(rows),"soil_10fold_baseline_results.csv")
    # Paired tests are valid only for models evaluated on identical folds.
    proposed=scores["SVM"]
    tests=[]
    for name,s in scores.items():
        if name=="SVM": continue
        t,pv=ttest_rel(proposed,s)
        try: wp=wilcoxon(proposed,s).pvalue
        except ValueError: wp=np.nan
        tests.append({"Comparison":"SVM vs "+name,"Mean_difference":(proposed-s).mean(),
                      "Paired_t_statistic":t,"Paired_t_p":pv,"Wilcoxon_p":wp})
    save_csv(pd.DataFrame(tests),"soil_paired_fold_tests.csv")
    print("Note: this file tests baseline models on common folds. It does not claim ARC-MVSVM significance.")
if __name__=="__main__": main()
