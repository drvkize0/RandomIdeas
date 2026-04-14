"""
Simplified Experiment: Hard-coded Clerk + Fusion-Robust User Training

The clerk is the identity — it just passes (a, b, c) through unchanged.
No training needed for it at all.

Goal: train the UserModel so that it produces a selection signal strong
enough for the fusion to pick the right slot regardless of fusion state.

We test this by training the user with randomised f_prev at every step,
then verifying a brand-new user model converges the same way.

Requirements: pip install torch
"""

import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

HIDDEN  = 32
K_DIM   = 3   # clerk outputs x directly — no transformation


# -----------------------------
# Dataset
# -----------------------------

class PermDataset(Dataset):
    """target = input[perm[index]]"""
    def __init__(self, n_samples, perm, seed=0):
        rng = random.Random(seed)
        self.data = []
        for _ in range(n_samples):
            vals = [rng.randint(-10, 10) for _ in range(3)]
            idx  = rng.randint(0, 2)
            x    = torch.tensor(vals, dtype=torch.float32)
            y    = x[perm[idx]].unsqueeze(0)
            self.data.append((x, idx, y))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]


# -----------------------------
# Model Components
# -----------------------------

class HardCodedClerk(nn.Module):
    """No parameters. Just returns x = (a, b, c) as the knowledge vector."""
    def forward(self, x):
        return x   # (B, 3)


class UserStream(nn.Module):
    """index -> selection signal (HIDDEN-dim)."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(3, 8)
        self.net   = nn.Sequential(
            nn.Linear(8, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
        )
    def forward(self, index):
        return self.net(self.embed(index))


class FusionStream(nn.Module):
    """(u=HIDDEN, k=K_DIM, f_prev=HIDDEN) -> f (HIDDEN)"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HIDDEN + K_DIM + HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        )
    def forward(self, u, k, f_prev):
        return self.net(torch.cat([u, k, f_prev], dim=-1))


class OutputHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(HIDDEN, 1)
    def forward(self, f):
        return self.out(f)


class SelectionModel(nn.Module):
    def __init__(self, user=None, noise_scale=0.0):
        super().__init__()
        self.clerk      = HardCodedClerk()        # frozen by nature — no params
        self.user       = user or UserStream()
        self.fusion     = FusionStream()
        self.head       = OutputHead()
        self.f_init     = nn.Parameter(torch.zeros(HIDDEN))
        self.noise_scale = noise_scale            # >0 randomises f_prev during training

    def _f0(self, B):
        if self.training and self.noise_scale > 0:
            return torch.randn(B, HIDDEN, device=self.f_init.device) * self.noise_scale
        return self.f_init.unsqueeze(0).expand(B, -1)

    def forward(self, x, index):
        B  = x.size(0)
        k  = self.clerk(x)            # (B, 3) — direct values, no transformation
        u  = self.user(index)         # (B, HIDDEN) — selection signal
        fp = self._f0(B)
        fp = self.fusion(u, k, fp)
        fp = self.fusion(u, k, fp)
        fp = self.fusion(u, k, fp)
        return self.head(fp)


# -----------------------------
# Helpers
# -----------------------------

loss_fn = nn.MSELoss()

def train_epoch(model, loader, opt):
    model.train(); total = 0.0
    for x, idx, y in loader:
        x, idx, y = x.to(device), idx.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x, idx), y)
        loss.backward(); opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)

def eval_mse(model, loader):
    model.eval(); total = 0.0
    with torch.no_grad():
        for x, idx, y in loader:
            x, idx, y = x.to(device), idx.to(device), y.to(device)
            total += loss_fn(model(x, idx), y).item() * x.size(0)
    return total / len(loader.dataset)

def sanity(model, perm, label):
    model.eval()
    names = ['a','b','c']
    with torch.no_grad():
        x   = torch.tensor([[3.,7.,-2.],[5.,1.,9.],[4.,8.,-6.]], device=device)
        idx = torch.tensor([0,1,2], device=device)
        pred = model(x, idx).squeeze(-1).cpu()
    print(f"  Sanity [{label}]:")
    for i in range(3):
        slot = perm[idx[i].item()]
        print(f"    index={idx[i].item()} -> {names[slot]}: "
              f"target={x[i,slot].item():.1f}  pred={pred[i].item():.2f}")

def freeze_except_user(model):
    for p in (list(model.fusion.parameters()) +
              list(model.head.parameters()) +
              [model.f_init]):
        p.requires_grad = False
    model.noise_scale = 0.0


# ============================================================
# Phase 1 — Train fusion+user+head together (normal perm 0->a,1->b,2->c)
#           Clerk is hard-coded; no Phase 0 needed.
# ============================================================

PERM_NORMAL = [0, 1, 2]

print("\n" + "="*60)
print("PHASE 1 — Train user+fusion+head (clerk is hard-coded identity)")
print("="*60)

torch.manual_seed(0); random.seed(0)
model = SelectionModel().to(device)
opt   = optim.Adam(model.parameters(), lr=1e-3)

tr_ds = PermDataset(8000, PERM_NORMAL, seed=1)
va_ds = PermDataset(2000, PERM_NORMAL, seed=2)
tr_ld = DataLoader(tr_ds, batch_size=64, shuffle=True)
va_ld = DataLoader(va_ds, batch_size=128)

for ep in range(20):
    tr = train_epoch(model, tr_ld, opt)
    va = eval_mse(model, va_ld)
    print(f"  Epoch {ep+1:02d} | train={tr:.4f} | val={va:.4f}")

sanity(model, PERM_NORMAL, "Phase 1")


# ============================================================
# Phase 2 — Freeze fusion+head, train new user w/ random fusion noise
#           Test: does user learn to be fusion-state independent?
# ============================================================

print("\n" + "="*60)
print("PHASE 2 — Freeze fusion+head, train new user with random fusion states")
print("="*60)

freeze_except_user(model)


def train_user(perm, label, noise_scale=1.0, seed=10):
    model.user         = UserStream().to(device)
    model.noise_scale  = noise_scale
    user_opt           = optim.Adam(model.user.parameters(), lr=1e-3)

    tr_ds = PermDataset(8000, perm, seed=seed)
    va_ds = PermDataset(2000, perm, seed=seed+1)
    tr_ld = DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=128)

    best = float('inf')
    for ep in range(20):
        tr = train_epoch(model, tr_ld, user_opt)
        # evaluate with noise OFF to measure clean performance
        model.noise_scale = 0.0
        va = eval_mse(model, va_ld)
        model.noise_scale = noise_scale
        if va < best: best = va
        print(f"  Epoch {ep+1:02d} | train={tr:.4f} | val(clean)={va:.4f}")

    model.noise_scale = 0.0
    sanity(model, perm, label)
    return best


print("\n--- UserModel_B  perm=[0->b, 1->c, 2->a]  (noise during training) ---")
best_B = train_user([1,2,0], "UserModel_B (0->b,1->c,2->a)", noise_scale=1.0, seed=20)

print("\n--- UserModel_C  perm=[0->c, 1->a, 2->b]  (never seen, noise during training) ---")
best_C = train_user([2,0,1], "UserModel_C (0->c,1->a,2->b)", noise_scale=1.0, seed=30)

print("\n--- UserModel_D  perm=[0->c, 1->b, 2->a]  (reverse, never seen, noise during training) ---")
best_D = train_user([2,1,0], "UserModel_D (0->c,1->b,2->a)", noise_scale=1.0, seed=40)


# ============================================================
# Robustness check: evaluate each user at varying noise levels
# ============================================================

print("\n" + "="*60)
print("ROBUSTNESS — val MSE at different fusion noise levels at eval time")
print("="*60)

def eval_at_noise(perm, label, user_module, noise_levels, seed=99):
    model.user = user_module
    va_ds = PermDataset(2000, perm, seed=seed)
    va_ld = DataLoader(va_ds, batch_size=128)
    print(f"\n  {label}")
    for ns in noise_levels:
        model.noise_scale = ns
        model.eval()
        mse = eval_mse(model, va_ld)
        print(f"    noise={ns:.1f}  val MSE={mse:.4f}")
    model.noise_scale = 0.0

# Re-train each user cleanly and save
users = {}
for perm, label, key, s in [
    ([0,1,2], "UserModel_A (0->a,1->b,2->c)", "A", 10),
    ([1,2,0], "UserModel_B (0->b,1->c,2->a)", "B", 20),
    ([2,0,1], "UserModel_C (0->c,1->a,2->b)", "C", 30),
    ([2,1,0], "UserModel_D (0->c,1->b,2->a)", "D", 40),
]:
    model.user        = UserStream().to(device)
    model.noise_scale = 1.0
    uo = optim.Adam(model.user.parameters(), lr=1e-3)
    ld = DataLoader(PermDataset(8000, perm, seed=s), batch_size=64, shuffle=True)
    for _ in range(20): train_epoch(model, ld, uo)
    users[key] = (perm, label, model.user)

noise_levels = [0.0, 0.5, 1.0, 2.0, 5.0]
for key, (perm, label, u) in users.items():
    eval_at_noise(perm, label, u, noise_levels)

print("\n" + "="*60)
print("SUMMARY — best val MSE (clean eval) after Phase 2 training")
print("="*60)
print(f"  UserModel_B: {best_B:.4f}")
print(f"  UserModel_C: {best_C:.4f}  <- never seen")
print(f"  UserModel_D: {best_D:.4f}  <- never seen")
