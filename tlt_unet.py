import torch
from torch import nn

class TemporalAttentionGate(nn.Module):
    """TAG-SC: sigmoid gate from encoder skip and decoder gating features."""
    def __init__(self, enc_dim, dec_dim, inter_dim):
        super().__init__()
        self.enc=nn.Linear(enc_dim,inter_dim,bias=False)
        self.dec=nn.Linear(dec_dim,inter_dim,bias=True)
        self.score=nn.Linear(inter_dim,1)
    def forward(self, skip, gate):
        a=torch.sigmoid(self.score(torch.tanh(self.enc(skip)+self.dec(gate))))
        return skip*a

class TLTUNet(nn.Module):
    """
    Paper-aligned sequence model:
    3-layer LSTM encoder (64,128,256), 4-layer/8-head Transformer
    bottleneck, temporal attention-gated skip, LSTM decoder, linear
    3-variable / 24-step forecasting output.
    """
    def __init__(self,input_dim=5,output_dim=3,horizon=24,
                 hidden=(64,128,256),transformer_layers=4,heads=8,dropout=.20):
        super().__init__()
        self.enc1=nn.LSTM(input_dim,hidden[0],batch_first=True)
        self.enc2=nn.LSTM(hidden[0],hidden[1],batch_first=True)
        self.enc3=nn.LSTM(hidden[1],hidden[2],batch_first=True)
        layer=nn.TransformerEncoderLayer(d_model=hidden[2],nhead=heads,
             dim_feedforward=hidden[2]*4,dropout=dropout,batch_first=True,
             norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,num_layers=transformer_layers)
        self.gate=TemporalAttentionGate(hidden[1],hidden[2],hidden[1])
        self.skip_proj=nn.Linear(hidden[1],hidden[2])
        self.decoder=nn.LSTM(hidden[2]*2,hidden[2],batch_first=True)
        self.dropout=nn.Dropout(dropout)
        self.output=nn.Linear(hidden[2],output_dim)
        self.horizon=horizon
    def forward(self,x):
        s1,_=self.enc1(x)
        s2,_=self.enc2(s1)
        s3,_=self.enc3(s2)
        z=self.transformer(s3)
        # Match skip sequence length; decoder gating uses transformer features.
        skip=self.gate(s2,z)
        skip=self.skip_proj(skip)
        fused=torch.cat([z,skip],dim=-1)
        dec,_=self.decoder(fused)
        # Last encoded state projected to all future lead times.
        context=self.dropout(dec[:,-1,:])
        return self.output(context).unsqueeze(1).repeat(1,self.horizon,1)
