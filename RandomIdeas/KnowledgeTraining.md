# 📄 **Paired User–Knowledge Architecture Experiment (Markdown Document)**

## **1. Overview**

This document describes an experiment to test a modular neural architecture consisting of:

- a **Knowledge Stream** (K0–K2)  
- a **User‑Context Stream** (U0–U2)  
- a **Fusion Stream** (F0–F2)  

Each stage receives **three inputs**:

```
(big_user_i, big_knowledge_i, fusion_{i-1})
```

and produces a new fusion vector:

```
fusion_i = F_i(big_user_i, big_knowledge_i, fusion_{i-1})
```

The architecture is designed so that:

- the **knowledge model** is reusable and frozen  
- the **user‑context model** is swappable  
- the **fusion model** learns how to combine them  
- the system can adapt to different user models without retraining knowledge  

This experiment tests whether the architecture works on a simple deterministic routing task.

---

## **2. Task Definition**

Given:

```
input = (a, b, c)
index ∈ {0, 1, 2}
```

The model must output:

```
output = input[index]
```

This is a pure logic task with no randomness or human preference.

---

## **3. Architecture**

### **User‑Context Stream**
Receives only the index:

```
index → embedding → user_small → big_u0 → big_u1 → big_u2
```

### **Knowledge Stream**
Receives only the tuple (a, b, c):

```
(a, b, c) → big_k0 → big_k1 → big_k2
```

### **Fusion Stream**
Each fusion layer receives:

```
(big_u_i, big_k_i, fusion_{i-1}) → fusion_i
```

### **Output**
```
output = linear(fusion2)
```

---

## **4. Experiment Phases**

### **Phase 1 — Train full model end‑to‑end**
Goal: verify the architecture can learn the routing task at all.

### **Phase 2 — Freeze knowledge + fusion, train a new user model**
Goal: test modularity.

We train:

- UserModel_A → normal routing  
- UserModel_B → rotated routing (0→b, 1→c, 2→a)  

Both must work with the same frozen knowledge + fusion modules.

---

## **5. Full PyTorch Code (Runnable in Colab)**

```python
# %% [markdown]
# Paired User–Knowledge Architecture Experiment
# Task: output = input[index]

# %% [code]
!pip install torch -q

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -----------------------------
# Dataset
# -----------------------------

class IndexSelectDataset(Dataset):
    def __init__(self, n_samples=10000, value_range=(-10, 10)):
        self.data = []
        for _ in range(n_samples):
            a = random.randint(*value_range)
            b = random.randint(*value_range)
            c = random.randint(*value_range)
            idx = random.randint(0, 2)
            x = torch.tensor([a, b, c], dtype=torch.float32)
            y = x[idx].unsqueeze(0)
            self.data.append((x, idx, y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

train_ds = IndexSelectDataset(8000)
val_ds   = IndexSelectDataset(2000)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)

# -----------------------------
# Model Components
# -----------------------------

class UserStream(nn.Module):
    def __init__(self, index_dim=3, embed_dim=8, hidden_dim=32, out_dim=32):
        super().__init__()
        self.embed = nn.Embedding(index_dim, embed_dim)
        self.small = nn.Linear(embed_dim, hidden_dim)
        self.big_u0 = nn.Linear(hidden_dim, hidden_dim)
        self.big_u1 = nn.Linear(hidden_dim, hidden_dim)
        self.big_u2 = nn.Linear(hidden_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, index, fusion_prev):
        e = self.embed(index)
        x = self.act(self.small(e))
        x = self.act(self.big_u0(x))
        x = self.act(self.big_u1(x))
        x = self.act(self.big_u2(x))
        return x

class KnowledgeStream(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=32, out_dim=32):
        super().__init__()
        self.big_k0 = nn.Linear(in_dim, hidden_dim)
        self.big_k1 = nn.Linear(hidden_dim, hidden_dim)
        self.big_k2 = nn.Linear(hidden_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x, fusion_prev):
        h = self.act(self.big_k0(x))
        h = self.act(self.big_k1(h))
        h = self.act(self.big_k2(h))
        return h

class FusionStream(nn.Module):
    def __init__(self, dim_u=32, dim_k=32, dim_f=32):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(dim_u + dim_k + dim_f, dim_f),
            nn.ReLU(),
            nn.Linear(dim_f, dim_f),
            nn.ReLU()
        )

    def forward(self, u, k, f_prev):
        x = torch.cat([u, k, f_prev], dim=-1)
        return self.fuse(x)

class OutputHead(nn.Module):
    def __init__(self, in_dim=32):
        super().__init__()
        self.out = nn.Linear(in_dim, 1)

    def forward(self, f):
        return self.out(f)

# -----------------------------
# Full Model
# -----------------------------

class PairedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.user = UserStream()
        self.knowledge = KnowledgeStream()
        self.fusion = FusionStream()
        self.output_head = OutputHead()
        self.fusion_init = nn.Parameter(torch.zeros(32))

    def forward(self, x, index):
        B = x.size(0)
        f_prev = self.fusion_init.unsqueeze(0).expand(B, -1)

        u0 = self.user(index, f_prev)
        k0 = self.knowledge(x, f_prev)
        f0 = self.fusion(u0, k0, f_prev)

        u1 = self.user(index, f0)
        k1 = self.knowledge(x, f0)
        f1 = self.fusion(u1, k1, f0)

        u2 = self.user(index, f1)
        k2 = self.knowledge(x, f1)
        f2 = self.fusion(u2, k2, f1)

        return self.output_head(f2)

# -----------------------------
# Training Utilities
# -----------------------------

def train_epoch(model, loader, opt, loss_fn):
    model.train()
    total = 0
    for x, idx, y in loader:
        x, idx, y = x.to(device), idx.to(device), y.to(device)
        opt.zero_grad()
        pred = model(x, idx)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)

def eval_epoch(model, loader, loss_fn):
    model.eval()
    total = 0
    with torch.no_grad():
        for x, idx, y in loader:
            x, idx, y = x.to(device), idx.to(device), y.to(device)
            pred = model(x, idx)
            loss = loss_fn(pred, y)
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)

# -----------------------------
# Train full model end-to-end
# -----------------------------

model = PairedModel().to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(20):
    tr = train_epoch(model, train_loader, opt, loss_fn)
    va = eval_epoch(model, val_loader, loss_fn)
    print(f"Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

# -----------------------------
# Sanity Check
# -----------------------------
model.eval()
with torch.no_grad():
    x = torch.tensor([[3,7,-2],[5,1,9],[4,4,4]], dtype=torch.float32).to(device)
    idx = torch.tensor([0,1,2]).to(device)
    pred = model(x, idx).squeeze(-1).cpu()
    print("\nSanity check:")
    for i in range(3):
        print(f"input={x[i].cpu().tolist()}, index={idx[i].item()}, "
              f"target={x[i, idx[i]].item():.2f}, pred={pred[i].item():.2f}")
```

---