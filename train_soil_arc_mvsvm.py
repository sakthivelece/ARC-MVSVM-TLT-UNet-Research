import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from config import SOIL_FILE, SOIL_FEATURES, SOIL_LABEL, SEED
from soil_model import ARCMVSVM, load_soil
from soil_rule import compare_existing_labels
from common import set_seed, save_csv

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data", default=SOIL_FILE)
    args=p.parse_args()
    set_seed()
    df, X, y = load_soil(args.data)
    # Report label agreement with the manuscript's Eq. (35), but do not
    # silently replace the CSV reference labels.
    agreement=compare_existing_labels(df)
    save_csv(pd.DataFrame({
        "N_samples":[len(df)],
        "CSV_fertile":[int((y==1).sum())],
        "CSV_low_fertility":[int((y==0).sum())],
        "Rule_label_agreement_percent":[100*agreement["Match"].mean()]
    }), "soil_dataset_audit.csv")
    Xtr,Xte,ytr,yte=train_test_split(
        X,y,test_size=0.30,random_state=SEED,stratify=y
    )
    model=ARCMVSVM().fit(Xtr,ytr)
    pred=model.predict(Xte)
    cm=confusion_matrix(yte,pred,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    print(classification_report(yte,pred,digits=4))
    print("Confusion matrix [ [TN,FP], [FN,TP] ]:")
    print(cm)
    joblib.dump({"model":model,"feature_names":SOIL_FEATURES},
                "ARC_MVSVM_model.joblib")
    save_csv(pd.DataFrame([{
        "TN":tn,"FP":fp,"FN":fn,"TP":tp,
        "Accuracy":(tn+tp)/len(yte),
        "Precision":tp/(tp+fp) if tp+fp else 0,
        "Recall":tp/(tp+fn) if tp+fn else 0,
        "F1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
    }]),"soil_test_metrics.csv")
    pd.DataFrame({"y_true":yte.to_numpy(),"y_pred":pred}).to_csv(
        "soil_test_predictions.csv",index=False)
    print("Saved ARC-MVSVM model and test predictions.")
if __name__=="__main__": main()
