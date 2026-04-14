"""
Paired User-Knowledge Architecture Experiment
Task: output = input[index]

Requirements: pip install torch
"""

import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# -----------------------------
# Dataset
# -----------------------------

class IndexSelectDataset(Dataset):
    def __init__(self, n_samples=10000, value_range=(-10, 10), rotate=False):
        """
        rotate=False: target = input[index]           (UserModel_A)
        rotate=True:  target = input[(index+1) % 3]  (UserModel_B: 0->b, 1->c, 2->a)
        """
        self.data = []
        for _ in range(n_samples):
            a = random.randint(*value_range)
            b = random.randint(*value_range)
            c = random.randint(*value_range)
            idx = random.randint(0, 2)
            x = torch.tensor([a, b, c], dtype=torch.float32)
            target_idx = (idx + 1) % 3 if rotate else idx
            y = x[target_idx].unsqueeze(0)
            self.data.append((x, idx, y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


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

    def forward(self, x):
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
            nn.ReLU(),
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


class KnowledgeDecoder(nn.Module):
    """Used only during Phase 0: decodes k -> (a, b, c) to pre-train knowledge."""
    def __init__(self, in_dim=32):
        super().__init__()
        self.head = nn.Linear(in_dim, 3)  # predict all 3 slots at once

    def forward(self, k):
        return self.head(k)


class PairedModel(nn.Module):
    def __init__(self, user_stream=None):
        super().__init__()
        self.user      = user_stream if user_stream is not None else UserStream()
        self.knowledge = KnowledgeStream()
        self.fusion    = FusionStream()
        self.output_head = OutputHead()
        self.fusion_init = nn.Parameter(torch.zeros(32))

    def forward(self, x, index):
        B    = x.size(0)
        fp   = self.fusion_init.unsqueeze(0).expand(B, -1)

        # Knowledge is computed once — independent of fusion state
        k = self.knowledge(x)

        # User+fusion iterate; knowledge is a fixed context at each step
        u0 = self.user(index, fp);  f0 = self.fusion(u0, k, fp)
        u1 = self.user(index, f0);  f1 = self.fusion(u1, k, f0)
        u2 = self.user(index, f1);  f2 = self.fusion(u2, k, f1)

        return self.output_head(f2)


# -----------------------------
# Training Utilities
# -----------------------------

def train_epoch(model, loader, opt, loss_fn):
    model.train()
    total = 0.0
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
    total = 0.0
    with torch.no_grad():
        for x, idx, y in loader:
            x, idx, y = x.to(device), idx.to(device), y.to(device)
            pred = model(x, idx)
            loss = loss_fn(pred, y)
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def sanity_check(model, label, rotate=False):
    model.eval()
    with torch.no_grad():
        x = torch.tensor([[3, 7, -2], [5, 1, 9], [4, 4, 4]], dtype=torch.float32).to(device)
        idx = torch.tensor([0, 1, 2]).to(device)
        pred = model(x, idx).squeeze(-1).cpu()
        print(f"\nSanity check [{label}]:")
        for i in range(3):
            raw_idx = idx[i].item()
            target_idx = (raw_idx + 1) % 3 if rotate else raw_idx
            target = x[i, target_idx].item()
            print(f"  input={x[i].cpu().tolist()}, index={raw_idx}, "
                  f"target={target:.2f}, pred={pred[i].item():.2f}")


# -----------------------------
# Phase 0 — Pre-train knowledge model in isolation
# No user model involved. Force k to encode all 3 slots.
# -----------------------------

print("\n" + "="*60)
print("PHASE 0 — Knowledge pre-training (no user, reconstruct a,b,c)")
print("="*60)

loss_fn     = nn.MSELoss()
pretrain_ds = IndexSelectDataset(8000)   # we only use x, ignore idx/y
pretrain_ld = DataLoader(pretrain_ds, batch_size=64, shuffle=True)

k_stream  = KnowledgeStream().to(device)
k_decoder = KnowledgeDecoder().to(device)
k_opt     = optim.Adam(list(k_stream.parameters()) + list(k_decoder.parameters()), lr=1e-3)

for epoch in range(20):
    k_stream.train(); k_decoder.train()
    total = 0.0
    for x, _idx, _y in pretrain_ld:
        x = x.to(device)
        k_opt.zero_grad()
        k    = k_stream(x)
        pred = k_decoder(k)          # predict [a, b, c]
        loss = loss_fn(pred, x)      # target is x itself
        loss.backward(); k_opt.step()
        total += loss.item() * x.size(0)
    print(f"  Epoch {epoch+1:02d} | recon_loss={total/len(pretrain_ds):.4f}")

# Verify: k encodes all slots
k_stream.eval(); k_decoder.eval()
with torch.no_grad():
    sample = torch.tensor([[3., 7., -2.], [5., 1., 9.]], device=device)
    pred   = k_decoder(k_stream(sample))
    print("\nReconstruction check:")
    for i in range(2):
        print(f"  input={sample[i].tolist()}, reconstructed={pred[i].tolist()}")


# -----------------------------
# Phase 1 — Freeze knowledge, train user+fusion+head
# -----------------------------

print("\n" + "="*60)
print("PHASE 1 — Freeze knowledge, train user+fusion+head")
print("="*60)

train_ds = IndexSelectDataset(8000)
val_ds   = IndexSelectDataset(2000)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False)

model = PairedModel().to(device)

# Replace the knowledge stream with the pre-trained one, freeze it
model.knowledge = k_stream
for param in model.knowledge.parameters():
    param.requires_grad = False

# Train everything else (user, fusion, output_head, fusion_init)
trainable = (list(model.user.parameters()) +
             list(model.fusion.parameters()) +
             list(model.output_head.parameters()) +
             [model.fusion_init])
opt = optim.Adam(trainable, lr=1e-3)

for epoch in range(20):
    tr = train_epoch(model, train_loader, opt, loss_fn)
    va = eval_epoch(model, val_loader, loss_fn)
    print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

sanity_check(model, "Phase 1 (pre-trained knowledge)")


# -----------------------------
# Phase 2 — Freeze knowledge + fusion + head, swap user
# -----------------------------

print("\n" + "="*60)
print("PHASE 2 — Freeze all, swap user model")
print("="*60)

for param in model.fusion.parameters():      param.requires_grad = False
for param in model.output_head.parameters(): param.requires_grad = False
model.fusion_init.requires_grad = False


def train_new_user(label, rotate):
    print(f"\n--- Training {label} (rotate={rotate}) ---")
    model.user = UserStream().to(device)
    user_opt   = optim.Adam(model.user.parameters(), lr=1e-3)

    ds_train  = IndexSelectDataset(8000, rotate=rotate)
    ds_val    = IndexSelectDataset(2000, rotate=rotate)
    ldr_train = DataLoader(ds_train, batch_size=64, shuffle=True)
    ldr_val   = DataLoader(ds_val,   batch_size=64, shuffle=False)

    best_val = float('inf')
    for epoch in range(20):
        tr = train_epoch(model, ldr_train, user_opt, loss_fn)
        va = eval_epoch(model, ldr_val, loss_fn)
        if va < best_val: best_val = va
        print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

    sanity_check(model, label, rotate=rotate)
    return best_val


class ArbitraryPermDataset(Dataset):
    """Dataset for any explicit slot permutation: target = input[perm[index]]."""
    def __init__(self, n_samples, perm, value_range=(-10, 10)):
        self.data = []
        for _ in range(n_samples):
            vals = [random.randint(*value_range) for _ in range(3)]
            idx  = random.randint(0, 2)
            x    = torch.tensor(vals, dtype=torch.float32)
            y    = x[perm[idx]].unsqueeze(0)
            self.data.append((x, idx, y))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]


def train_new_user_perm(label, perm):
    """Train a fresh user stream for an arbitrary explicit permutation."""
    print(f"\n--- Training {label} | perm={perm} ---")
    model.user = UserStream().to(device)
    user_opt   = optim.Adam(model.user.parameters(), lr=1e-3)

    ds_train  = ArbitraryPermDataset(8000, perm)
    ds_val    = ArbitraryPermDataset(2000, perm)
    ldr_train = DataLoader(ds_train, batch_size=64, shuffle=True)
    ldr_val   = DataLoader(ds_val,   batch_size=64, shuffle=False)

    best_val = float('inf')
    for epoch in range(20):
        tr = train_epoch(model, ldr_train, user_opt, loss_fn)
        va = eval_epoch(model, ldr_val, loss_fn)
        if va < best_val: best_val = va
        print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

    # Sanity check: show predictions vs expected for each index
    model.eval()
    names = ['a', 'b', 'c']
    with torch.no_grad():
        x   = torch.tensor([[3., 7., -2.], [5., 1., 9.], [4., 8., -6.]], device=device)
        idx = torch.tensor([0, 1, 2], device=device)
        pred = model(x, idx).squeeze(-1).cpu()
        print(f"\n  Sanity check [{label}]:")
        for i in range(3):
            target_slot = perm[idx[i].item()]
            target = x[i, target_slot].item()
            print(f"    input={x[i].cpu().tolist()}, index={idx[i].item()} "
                  f"-> slot {names[target_slot]}, target={target:.1f}, pred={pred[i].item():.2f}")
    return best_val


best_A = train_new_user("UserModel_A (0->a, 1->b, 2->c)", rotate=False)
best_B = train_new_user("UserModel_B (0->b, 1->c, 2->a)", rotate=True)

# UserModel_C: completely unseen permutation (0->c, 1->a, 2->b)
# Never appeared in Phase 0 or Phase 1 training
best_C = train_new_user_perm("UserModel_C (0->c, 1->a, 2->b)", perm=[2, 0, 1])

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"  UserModel_A (0->a,1->b,2->c) best val MSE: {best_A:.4f}")
print(f"  UserModel_B (0->b,1->c,2->a) best val MSE: {best_B:.4f}")
print(f"  UserModel_C (0->c,1->a,2->b) best val MSE: {best_C:.4f}  <- never seen before")
print()
print("  If UserModel_C converges similarly to A and B, the clerk")
print("  successfully serves arbitrary user inputs without retraining.")
