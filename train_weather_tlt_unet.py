import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from weather_data import load_weather,chronological_windows
from tlt_unet import TLTUNet
from config import WEATHER_FILE,SEED
from common import set_seed,save_csv

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default=WEATHER_FILE)
    p.add_argument("--epochs",type=int,default=50); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001); a=p.parse_args()
    set_seed()
    device="cuda" if torch.cuda.is_available() else "cpu"
    df=load_weather(a.data)
    Xtr,Ytr,Xte,Yte_scaled,Yte,scaler,tscaler,split=chronological_windows(df)
    # Chronological validation tail carved out of training windows.
    nval=max(1,int(.20*len(Xtr)))
    Xfit,Yfit=Xtr[:-nval],Ytr[:-nval]; Xval,Yval=Xtr[-nval:],Ytr[-nval:]
    train=DataLoader(TensorDataset(torch.tensor(Xfit),torch.tensor(Yfit)),
                     batch_size=a.batch_size,shuffle=True)
    valx=torch.tensor(Xval,device=device); valy=torch.tensor(Yval,device=device)
    model=TLTUNet().to(device); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    loss_fn=nn.MSELoss(); best=float("inf"); patience=0
    for epoch in range(a.epochs):
        model.train()
        for xb,yb in train:
            xb=xb.to(device); yb=yb.to(device)
            opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad(): vloss=loss_fn(model(valx),valy).item()
        print(f"Epoch {epoch+1}/{a.epochs} val_MSE={vloss:.6f}")
        if vloss<best:
            best=vloss; patience=0
            torch.save({"model":model.state_dict(),"input_scaler_mean":scaler.mean_,
              "input_scaler_scale":scaler.scale_,"target_scaler_mean":tscaler.mean_,
              "target_scaler_scale":tscaler.scale_},"TLT_UNet_model.pt")
        else:
            patience+=1
            if patience>=10: break
    # Predict held-out test sequences.
    ckpt=torch.load("TLT_UNet_model.pt",map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model"]); model.eval()
    with torch.no_grad():
        pred=model(torch.tensor(Xte,device=device)).cpu().numpy()
    pred_raw=tscaler.inverse_transform(pred.reshape(-1,3)).reshape(pred.shape)
    np.savez("weather_test_predictions.npz",y_true=Yte,y_pred=pred_raw)
    print("Saved TLT_UNet_model.pt and weather_test_predictions.npz")
if __name__=="__main__": main()
