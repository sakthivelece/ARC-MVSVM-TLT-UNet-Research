import argparse, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import SOIL_FILE, SOIL_FEATURES
from common import save_csv

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default=SOIL_FILE)
    p.add_argument("--model",default="ARC_MVSVM_model.joblib")
    p.add_argument("--sample",type=int,default=0)
    a=p.parse_args()
    try:
        import shap
    except ImportError as e:
        raise SystemExit("Install shap: pip install shap") from e
    df=pd.read_csv(a.data)
    X=df[SOIL_FEATURES].apply(pd.to_numeric,errors="coerce")
    obj=joblib.load(a.model); model=obj["model"]
    # KernelExplainer is model-agnostic; background/sample are capped for cost.
    background=X.sample(min(40,len(X)),random_state=42)
    explain=X.sample(min(100,len(X)),random_state=43)
    explainer=shap.KernelExplainer(lambda z:model.predict_proba(z)[:,1],
                                  background.to_numpy())
    values=explainer.shap_values(explain.to_numpy(),nsamples=100)
    if isinstance(values,list): values=values[-1]
    mean_abs=np.abs(values).mean(axis=0)
    imp=pd.DataFrame({"Feature":SOIL_FEATURES,"Mean_abs_SHAP":mean_abs})
    imp=imp.sort_values("Mean_abs_SHAP",ascending=False)
    save_csv(imp,"soil_shap_importance.csv")
    shap.summary_plot(values,explain,show=False)
    plt.tight_layout(); plt.savefig("soil_shap_summary.png",dpi=300); plt.close()
    # LIME is a separate local explanation for the selected sample.
    try:
        from lime.lime_tabular import LimeTabularExplainer
        train=X.dropna().to_numpy()
        lime=LimeTabularExplainer(train,feature_names=SOIL_FEATURES,
             class_names=["Low fertility","Fertile"],mode="classification",
             discretize_continuous=True,random_state=42)
        row=X.iloc[[a.sample]].fillna(X.median()).to_numpy()[0]
        exp=lime.explain_instance(row,model.predict_proba,num_features=12)
        pd.DataFrame(exp.as_list(),columns=["Feature_condition","LIME_weight"]).to_csv(
            "soil_lime_sample_explanation.csv",index=False)
        exp.save_to_file("soil_lime_sample.html")
    except ImportError:
        print("LIME not installed; run: pip install lime")
if __name__=="__main__": main()
