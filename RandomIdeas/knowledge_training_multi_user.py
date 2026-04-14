"""
Multi-User Knowledge Architecture Experiment
Hypothesis: training the knowledge+fusion backbone against more diverse user
models (all 6 permutations of index->slot) makes it generalize better when a
brand-new user model is plugged in.

Comparison:
  Baseline  — backbone trained on 1 permutation (normal: 0->a, 1->b, 2->c)
  Multi     — backbone trained on 5 permutations simultaneously
Both are then frozen and a *held-out* permutation (reverse: 0->c, 1->b, 2->a)
is used to train a fresh user model. We compare final val MSE.

Requirements: pip install torch
"""

import itertools, random, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN = 32

# All 6 permutations of (a, b, c) slots
ALL_PERMS = list(itertools.permutations([0, 1, 2]))  # e.g. (0,1,2), (0,2,1), ...
TRAIN_PERMS = ALL_PERMS[:5]   # used during backbone training
HELD_OUT    = ALL_PERMS[5]    # (2,1,0): index 0->c, 1->b, 2->a  — never seen during Phase 1

print("Train permutations:", TRAIN_PERMS)
print("Held-out permutation:", HELD_OUT)


# -----------------------------
# Dataset
# -----------------------------

class PermDataset(Dataset):
    """Each sample has a random (a,b,c) tuple, a random index 0/1/2, and a
    target determined by perm: target = input[perm[index]]."""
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


class MultiPermDataset(Dataset):
    """Interleaves samples from multiple permutations.
    The 'user context' is the perm index (0-4) rather than just 0/1/2."""
    def __init__(self, n_per_perm, perms, seed=0):
        rng = random.Random(seed)
        self.data = []
        for perm_id, perm in enumerate(perms):
            for _ in range(n_per_perm):
                vals = [rng.randint(-10, 10) for _ in range(3)]
                idx  = rng.randint(0, 2)
                x    = torch.tensor(vals, dtype=torch.float32)
                y    = x[perm[idx]].unsqueeze(0)
                # user context = perm_id * 3 + idx  (unique token per perm+index combo)
                user_token = perm_id * 3 + idx
                self.data.append((x, user_token, y))
        random.Random(seed + 1).shuffle(self.data)

    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]


# -----------------------------
# Model Components
# -----------------------------

class UserStream(nn.Module):
    def __init__(self, vocab_size=3):
        super().__init__()
        self.embed   = nn.Embedding(vocab_size, 8)
        self.small   = nn.Linear(8, HIDDEN)
        self.big_u0  = nn.Linear(HIDDEN, HIDDEN)
        self.big_u1  = nn.Linear(HIDDEN, HIDDEN)
        self.big_u2  = nn.Linear(HIDDEN, HIDDEN)
        self.act     = nn.ReLU()

    def forward(self, token, _fusion_prev):
        x = self.act(self.small(self.embed(token)))
        x = self.act(self.big_u0(x))
        x = self.act(self.big_u1(x))
        return self.act(self.big_u2(x))


class KnowledgeStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.l0  = nn.Linear(3, HIDDEN)
        self.l1  = nn.Linear(HIDDEN, HIDDEN)
        self.l2  = nn.Linear(HIDDEN, HIDDEN)
        self.act = nn.ReLU()

    def forward(self, x, _fusion_prev):
        h = self.act(self.l0(x))
        h = self.act(self.l1(h))
        return self.act(self.l2(h))


class FusionStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(HIDDEN * 3, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),     nn.ReLU(),
        )

    def forward(self, u, k, f):
        return self.fuse(torch.cat([u, k, f], dim=-1))


class PairedModel(nn.Module):
    def __init__(self, user_vocab=3):
        super().__init__()
        self.user      = UserStream(vocab_size=user_vocab)
        self.knowledge = KnowledgeStream()
        self.fusion    = FusionStream()
        self.head      = nn.Linear(HIDDEN, 1)
        self.f_init    = nn.Parameter(torch.zeros(HIDDEN))

    def forward(self, x, token):
        B    = x.size(0)
        fp   = self.f_init.unsqueeze(0).expand(B, -1)
        for _ in range(3):
            u  = self.user(token, fp)
            k  = self.knowledge(x, fp)
            fp = self.fusion(u, k, fp)
        return self.head(fp)


# -----------------------------
# Helpers
# -----------------------------

loss_fn = nn.MSELoss()

def train_epoch(model, loader, opt):
    model.train(); total = 0.0
    for x, tok, y in loader:
        x, tok, y = x.to(device), tok.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x, tok), y)
        loss.backward(); opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)

def eval_mse(model, loader):
    model.eval(); total = 0.0
    with torch.no_grad():
        for x, tok, y in loader:
            x, tok, y = x.to(device), tok.to(device), y.to(device)
            total += loss_fn(model(x, tok), y).item() * x.size(0)
    return total / len(loader.dataset)

def freeze_backbone(model):
    for p in (list(model.knowledge.parameters()) +
              list(model.fusion.parameters()) +
              [model.head.weight, model.head.bias, model.f_init]):
        p.requires_grad = False

def train_new_user(model, perm, label, epochs=30, seed=99):
    """Swap in a fresh user stream (vocab=3) and train it on a single perm."""
    model.user = UserStream(vocab_size=3).to(device)
    opt        = optim.Adam(model.user.parameters(), lr=1e-3)
    tr_ds      = PermDataset(8000, perm, seed=seed)
    va_ds      = PermDataset(2000, perm, seed=seed + 1)
    tr_ld      = DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_ld      = DataLoader(va_ds, batch_size=128)
    best_val   = float('inf')
    for ep in range(epochs):
        tr = train_epoch(model, tr_ld, opt)
        va = eval_mse(model, va_ld)
        if va < best_val: best_val = va
        print(f"  [{label}] Epoch {ep+1:02d} | train={tr:.4f} | val={va:.4f}")
    print(f"  => best val MSE: {best_val:.4f}")
    return best_val


# ============================================================
# EXPERIMENT A — Baseline backbone (trained on 1 permutation)
# ============================================================

print("\n" + "=" * 60)
print("BASELINE — Backbone trained on 1 permutation (normal 0->a,1->b,2->c)")
print("=" * 60)

torch.manual_seed(0); random.seed(0)
baseline_model = PairedModel(user_vocab=3).to(device)
opt_b = optim.Adam(baseline_model.parameters(), lr=1e-3)

tr_ds_b = PermDataset(8000, perm=(0, 1, 2), seed=10)
va_ds_b = PermDataset(2000, perm=(0, 1, 2), seed=11)
tr_ld_b = DataLoader(tr_ds_b, batch_size=64, shuffle=True)
va_ld_b = DataLoader(va_ds_b, batch_size=128)

for ep in range(20):
    tr = train_epoch(baseline_model, tr_ld_b, opt_b)
    va = eval_mse(baseline_model, va_ld_b)
    print(f"  Epoch {ep+1:02d} | train={tr:.4f} | val={va:.4f}")

freeze_backbone(baseline_model)

print("\n  -- Plug in new user model for HELD-OUT permutation --")
baseline_held_out_mse = train_new_user(
    baseline_model, HELD_OUT,
    label=f"Baseline -> held-out {HELD_OUT}"
)


# ============================================================
# EXPERIMENT B — Multi-user backbone (trained on 5 permutations)
# ============================================================

print("\n" + "=" * 60)
print("MULTI — Backbone trained on 5 permutations simultaneously")
print("=" * 60)

torch.manual_seed(0); random.seed(0)
# vocab = 5 perms * 3 indices = 15 tokens
multi_model = PairedModel(user_vocab=15).to(device)
opt_m = optim.Adam(multi_model.parameters(), lr=1e-3)

tr_ds_m = MultiPermDataset(n_per_perm=1600, perms=TRAIN_PERMS, seed=20)  # ~8000 total
va_ds_m = MultiPermDataset(n_per_perm=400,  perms=TRAIN_PERMS, seed=21)  # ~2000 total
tr_ld_m = DataLoader(tr_ds_m, batch_size=64, shuffle=True)
va_ld_m = DataLoader(va_ds_m, batch_size=128)

for ep in range(20):
    tr = train_epoch(multi_model, tr_ld_m, opt_m)
    va = eval_mse(multi_model, va_ld_m)
    print(f"  Epoch {ep+1:02d} | train={tr:.4f} | val={va:.4f}")

freeze_backbone(multi_model)

print("\n  -- Plug in new user model for HELD-OUT permutation --")
multi_held_out_mse = train_new_user(
    multi_model, HELD_OUT,
    label=f"Multi -> held-out {HELD_OUT}"
)


# ============================================================
# Summary
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY — Held-out permutation val MSE after 30 epochs")
print("=" * 60)
print(f"  Baseline backbone (1 perm)  : {baseline_held_out_mse:.4f}")
print(f"  Multi-user backbone (5 perm): {multi_held_out_mse:.4f}")
improvement = (baseline_held_out_mse - multi_held_out_mse) / baseline_held_out_mse * 100
if improvement > 0:
    print(f"  => Multi-user is {improvement:.1f}% better")
else:
    print(f"  => Multi-user is {-improvement:.1f}% worse (no gain from diversity)")
