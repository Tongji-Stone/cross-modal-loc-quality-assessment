"""
Train adaptive weight network (MLP)
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pathlib

def generate_data(n=5000, seed=42):
    rs = np.random.RandomState(seed)
    feats, tgts = [], []
    for _ in range(n):
        st = rs.choice(["corridor","hall","outdoor"])
        li = rs.uniform(0.05, 0.95)
        ge = rs.uniform(0.05, 0.95)
        oh = {"corridor":[1,0,0],"hall":[0,1,0],"outdoor":[0,0,1]}[st]
        base = {"corridor":0.65,"hall":0.50,"outdoor":0.35}[st]
        lf = {"corridor":0.20,"hall":0.15,"outdoor":0.10}[st]
        gf = {"corridor":-0.10,"hall":-0.05,"outdoor":-0.15}[st]
        wv = np.clip(base + lf*li + gf*ge + rs.normal(0,0.03), 0.05, 0.95)
        feats.append(oh + [li, ge])
        tgts.append([wv, 1.0-wv])
    return np.array(feats,np.float32), np.array(tgts,np.float32)

class WDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
    def __len__(self): return len(self.x)
    def __getitem__(self,i): return self.x[i], self.y[i]

class MLP(nn.Module):
    def __init__(self, inp=5, hids=[16,8]):
        super().__init__()
        layers = []
        for h in hids:
            layers += [nn.Linear(inp, h), nn.ReLU()]
            inp = h
        layers.append(nn.Linear(inp, 2))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return torch.softmax(self.net(x), dim=1)

def train(x, y, epochs=200, bs=64, lr=0.01):
    loader = DataLoader(WDataset(x,y), batch_size=bs, shuffle=True)
    model = MLP()
    opt = optim.Adam(model.parameters(), lr=lr)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    for ep in range(epochs):
        s = 0.0
        for f,t in loader:
            p = model(f)
            loss = loss_fn(p, t)
            opt.zero_grad(); loss.backward(); opt.step()
            s += loss.item()
        sch.step()
        if (ep+1)%40 == 0:
            print(f"Epoch {ep+1}/{epochs}, Loss: {s/len(loader):.6f}")
    model.eval()
    pred = model(torch.from_numpy(x)).detach().numpy()
    err = np.abs(pred - y).mean(axis=0)
    print(f"MAE: w_v={err[0]:.4f}, w_l={err[1]:.4f}")
    return model

def export(model, path=None):
    if path is None:
        path = str(pathlib.Path(__file__).parent / "trained_weights.npz")
    sd = model.state_dict()
    np.savez(path, W1=sd["net.0.weight"].numpy().T, b1=sd["net.0.bias"].numpy(),
             W2=sd["net.2.weight"].numpy().T, b2=sd["net.2.bias"].numpy(),
             W3=sd["net.4.weight"].numpy().T, b3=sd["net.4.bias"].numpy())
    print(f"Exported to {path}")

def test(model):
    model.eval()
    cases = [
        ([1,0,0,0.8,0.6], "corridor good light"),
        ([1,0,0,0.2,0.6], "corridor dark"),
        ([0,1,0,0.6,0.5], "hall medium"),
        ([0,0,1,0.9,0.3], "outdoor good light"),
        ([0,0,1,0.1,0.8], "outdoor very dark"),
    ]
    print("\nValidation:")
    with torch.no_grad():
        for feat, label in cases:
            inp = torch.from_numpy(np.array([feat], np.float32))
            out = model(inp).numpy()[0]
            s = "visual" if out[0]>0.6 else ("lidar" if out[1]>0.6 else "balanced")
            print(f"{label:25s} w_v={out[0]:.4f} w_l={out[1]:.4f} [{s}]")

if __name__ == "__main__":
    print("="*50)
    print("Training MLP Weight Network")
    print("="*50)
    x, y = generate_data(5000)
    model = train(x, y)
    test(model)
    export(model)
