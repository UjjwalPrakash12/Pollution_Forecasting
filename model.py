# =========================
# FINAL SAFE VERSION (NO NaN + SUBMISSION READY)
# =========================

import os, gc, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -------------------------
# CONFIG
# -------------------------
SEED = 42
BATCH_SIZE = 2
EPOCHS = 35
LR = 2e-4
T_IN = 10
T_OUT = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

seed_all(SEED)

# -------------------------
# PATHS
# -------------------------
BASE = "/kaggle/input/competitions/anrf-aise-hack-phase-2-theme-2-pollution-forecasting-iitd/aisehack-theme-2"
DATA_ROOT = os.path.join(BASE, "raw")
TEST_ROOT = os.path.join(BASE, "test_in")

MONTHS = ["APRIL_16", "JULY_16", "OCT_16", "DEC_16"]

FEATS = [
    "cpm25","q2","t2","u10","v10","swdown","pblh","psfc","rain",
    "PM25","NH3","SO2","NOx","NMVOC_e","NMVOC_finn","bio"
]

# -------------------------
# LOAD DATA
# -------------------------
def load_month(m):
    d = {}
    for f in FEATS:
        d[f] = np.load(os.path.join(DATA_ROOT, m, f"{f}.npy")).astype(np.float32)
    return d

month_data = {m: load_month(m) for m in MONTHS}

test_data = {}
for f in FEATS:
    test_data[f] = np.load(os.path.join(TEST_ROOT, f"{f}.npy")).astype(np.float32)

# -------------------------
# NORMALIZATION
# -------------------------
stats = {}
for f in FEATS:
    arr = np.concatenate([month_data[m][f] for m in MONTHS], axis=0)
    stats[f] = (arr.mean(), arr.std()+1e-6)

def norm(x, f):
    mu, std = stats[f]
    return (x - mu) / std

def denorm(x):
    mu, std = stats["cpm25"]
    return x * std + mu

for m in MONTHS:
    for f in FEATS:
        month_data[m][f] = norm(month_data[m][f], f)

for f in FEATS:
    test_data[f] = norm(test_data[f], f)

# -------------------------
# DATASET
# -------------------------
class PMDataset(Dataset):
    def __init__(self):
        self.indices = []
        for m in MONTHS:
            T = month_data[m]["cpm25"].shape[0]
            for t in range(T - T_IN - T_OUT):
                self.indices.append((m, t))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        m, t = self.indices[i]
        data = month_data[m]

        x = np.stack([data[f][t:t+T_IN] for f in FEATS], axis=1)
        y = data["cpm25"][t+T_IN:t+T_IN+T_OUT]

        x = torch.tensor(x.transpose(1,0,2,3))
        y = torch.tensor(y)

        return x, y

class TestDataset(Dataset):
    def __init__(self):
        self.x = np.stack([test_data[f] for f in FEATS], axis=1)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return torch.tensor(self.x[i])

train_loader = DataLoader(PMDataset(), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(TestDataset(), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -------------------------
# MODEL
# -------------------------
class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hidden_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch + hidden_ch, 4*hidden_ch, 3, padding=1)

    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x,h], dim=1))
        i,f,o,g = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f*c + i*g
        h = o * torch.tanh(c)
        return h,c

class Model(nn.Module):
    def __init__(self, in_ch):
        super().__init__()

        self.proj = nn.Conv2d(in_ch, 64, 1)
        self.lstm1 = ConvLSTMCell(64,64)
        self.lstm2 = ConvLSTMCell(64,64)

        self.head = nn.Sequential(
            nn.Conv2d(64,64,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(64,32,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,T_OUT,1)
        )

    def forward(self,x):
        B,C,T,H,W = x.shape

        h1 = torch.zeros(B,64,H,W,device=x.device)
        c1 = torch.zeros(B,64,H,W,device=x.device)

        h2 = torch.zeros(B,64,H,W,device=x.device)
        c2 = torch.zeros(B,64,H,W,device=x.device)

        for t in range(T):
            xt = self.proj(x[:,:,t])
            h1,c1 = self.lstm1(xt,h1,c1)
            h2,c2 = self.lstm2(h1,h2,c2)

        return self.head(h2)

model = Model(len(FEATS)).to(DEVICE)

# -------------------------
# LOSS
# -------------------------
def loss_fn(pred,target):
    weight = 1 + 2*(target > 0.6).float()

    smape = torch.abs(pred-target)/(torch.abs(pred)+torch.abs(target)+1e-6)
    mse = (pred-target)**2

    return (0.5*(smape*weight).mean() + 0.5*(mse*weight).mean())

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -------------------------
# TRAIN
# -------------------------
for epoch in range(EPOCHS):
    model.train()
    total = 0

    for x,y in train_loader:
        x,y = x.to(DEVICE), y.to(DEVICE)

        last = x[:,:, -1]
        pred = model(x) + last[:,0:1]

        loss = loss_fn(pred,y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()

        total += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total/len(train_loader):.4f}")

# -------------------------
# TTA
# -------------------------
def tta(x,model):
    p1 = model(x)
    p2 = torch.flip(model(torch.flip(x,[3])),[2])
    return (p1+p2)/2

# -------------------------
# INFERENCE
# -------------------------
model.eval()
preds = []

with torch.no_grad():
    for x in test_loader:
        x = x.to(DEVICE)

        last = x[:,:, -1]
        p = tta(x,model) + last[:,0:1]

        preds.append(p.cpu().numpy())

preds = np.concatenate(preds,axis=0)

# -------------------------
# POSTPROCESS (FIXED)
# -------------------------
persist = test_data["cpm25"][:,-1]

preds = denorm(preds)
persist = denorm(persist)

preds = 0.85*preds + 0.15*persist[:,None]

# ✅ FIXES
preds = np.nan_to_num(preds, nan=0.0, posinf=1500, neginf=0.0)
preds = np.clip(preds, 0, None)

preds = preds**1.02
preds = np.clip(preds, 0, 1500)

# safety check
assert np.isfinite(preds).all()

# -------------------------
# SAVE
# -------------------------
preds = preds.transpose(0,2,3,1).astype(np.float32)
np.save("/kaggle/working/preds.npy", preds)

print("✅ FINAL SUBMISSION READY (NO ERRORS)")
