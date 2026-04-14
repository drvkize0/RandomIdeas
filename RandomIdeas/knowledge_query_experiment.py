"""
Query-Based User-Knowledge Architecture Experiment
Task: output = input[index]

Architecture:
  - Clerk (ClerkModel): takes x=(a,b,c), emits slot keys + raw values.
                        Keys are learned positional labels, one per slot.
                        Values are just x's elements — no transformation.
  - Customer (CustomerModel): takes ANY input, produces a query vector.
                              Trained to express its input as a query that
                              matches the right slot key in the clerk.
  - Retrieval: scaled dot-product attention — customer's query vs clerk's
               slot keys → soft-select the matching value from x.

Key property: the clerk's slot-keys become a universal vocabulary.
Any customer (for any permutation, any input modality) just needs to learn
to map its inputs to the right slot-key.  Clerk is trained once and frozen.

Requirements: pip install torch
"""

import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

KEY_DIM = 16   # dimension of slot keys / query vectors
N_SLOTS = 3    # number of slots in the knowledge tuple


# -------------------------------------------------------------------
# Dataset
# -------------------------------------------------------------------

class PermDataset(Dataset):
    """
    target = x[perm[index]]

    perm is an explicit list mapping index -> slot, e.g.
      [0, 1, 2]  ->  identity  (0->a, 1->b, 2->c)
      [1, 2, 0]  ->  rotation  (0->b, 1->c, 2->a)
      [2, 0, 1]  ->  other     (0->c, 1->a, 2->b)
    """
    def __init__(self, n_samples, perm, seed=0, value_range=(-10, 10)):
        rng = random.Random(seed)
        self.data = []
        for _ in range(n_samples):
            vals = [rng.randint(*value_range) for _ in range(N_SLOTS)]
            idx  = rng.randint(0, N_SLOTS - 1)
            x    = torch.tensor(vals, dtype=torch.float32)
            y    = x[perm[idx]].unsqueeze(0)
            self.data.append((x, idx, y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


# -------------------------------------------------------------------
# Model Components
# -------------------------------------------------------------------

class ClerkModel(nn.Module):
    """
    Organises x into an addressable key-value store.

    Keys  — learned slot embeddings (one per slot, independent of x values).
             These become the universal interface vocabulary once trained.
    Values — x's raw elements; selecting slot i returns x[i].
    """
    def __init__(self, n_slots=N_SLOTS, key_dim=KEY_DIM):
        super().__init__()
        self.slot_keys = nn.Embedding(n_slots, key_dim)
        self.register_buffer('slot_ids', torch.arange(n_slots))

    def forward(self, x):
        # x: [B, N_SLOTS]
        B    = x.size(0)
        keys = self.slot_keys(self.slot_ids)         # [N_SLOTS, key_dim]
        keys = keys.unsqueeze(0).expand(B, -1, -1)   # [B, N_SLOTS, key_dim]
        vals = x.unsqueeze(-1)                        # [B, N_SLOTS, 1]
        return keys, vals


class CustomerModel(nn.Module):
    """
    Receives an input and produces a query to send to the clerk.

    For integer inputs (an index), a simple embedding suffices.
    For richer inputs, replace the body with any encoder — MLP, LSTM,
    transformer, etc. — that outputs a [B, key_dim] tensor.

    The only contract: output shape must be [B, KEY_DIM].
    """
    def __init__(self, n_inputs=N_SLOTS, key_dim=KEY_DIM):
        super().__init__()
        self.query_embed = nn.Embedding(n_inputs, key_dim)

    def forward(self, inp):
        return self.query_embed(inp)   # [B, key_dim]


class QueryRetrievalModel(nn.Module):
    """
    Full model: customer queries the clerk via scaled dot-product attention.

      output = softmax(K @ q^T / sqrt(D)) . V

    where K = clerk slot-keys, V = clerk slot-values, q = customer query.
    """
    def __init__(self, customer=None):
        super().__init__()
        self.clerk    = ClerkModel()
        self.customer = customer if customer is not None else CustomerModel()

    def forward(self, x, inp):
        keys, vals = self.clerk(x)       # [B, N, D], [B, N, 1]
        query      = self.customer(inp)  # [B, D]

        # Scaled dot-product attention
        D      = query.size(-1)
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / (D ** 0.5)  # [B, N]
        attn   = torch.softmax(scores, dim=-1)                                   # [B, N]
        output = (attn.unsqueeze(-1) * vals).sum(dim=1)                          # [B, 1]
        return output, attn


# -------------------------------------------------------------------
# Training utilities
# -------------------------------------------------------------------

loss_fn = nn.MSELoss()


def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x, idx, y in loader:
        x, idx, y = x.to(device), idx.to(device), y.to(device)
        opt.zero_grad()
        pred, _ = model(x, idx)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def eval_epoch(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, idx, y in loader:
            x, idx, y = x.to(device), idx.to(device), y.to(device)
            pred, _ = model(x, idx)
            loss = loss_fn(pred, y)
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def sanity_check(model, label, perm):
    """Show predictions and attention weights for 3 sample inputs."""
    model.eval()
    names = ['a', 'b', 'c']
    with torch.no_grad():
        x   = torch.tensor([[3., 7., -2.], [5., 1., 9.], [4., 8., -6.]], device=device)
        idx = torch.tensor([0, 1, 2], device=device)
        pred, attn = model(x, idx)
        pred = pred.squeeze(-1).cpu()
        perm_str = [f"{i}->{names[perm[i]]}" for i in range(N_SLOTS)]
        print(f"\n  Sanity check [{label}] | perm=[{', '.join(perm_str)}]:")
        for i in range(3):
            target_slot = perm[idx[i].item()]
            target      = x[i, target_slot].item()
            attn_str    = "  ".join(f"{names[j]}={attn[i, j]:.2f}" for j in range(N_SLOTS))
            print(f"    index={idx[i].item()} -> slot {names[target_slot]} "
                  f"| target={target:.1f}  pred={pred[i]:.2f}  |  attn: {attn_str}")


# -------------------------------------------------------------------
# Phase 1 — Train clerk + base customer together
#           (base permutation: identity 0->a, 1->b, 2->c)
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 1 — Train clerk + base customer (identity permutation)")
print("="*60)

PERM_BASE = [0, 1, 2]
train_ds  = PermDataset(8000, PERM_BASE, seed=0)
val_ds    = PermDataset(2000, PERM_BASE, seed=1)
train_ldr = DataLoader(train_ds, batch_size=64, shuffle=True)
val_ldr   = DataLoader(val_ds,   batch_size=64, shuffle=False)

model = QueryRetrievalModel().to(device)
opt   = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(20):
    tr = train_epoch(model, train_ldr, opt)
    va = eval_epoch(model, val_ldr)
    print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

sanity_check(model, "Phase 1 base customer", PERM_BASE)


# -------------------------------------------------------------------
# Phase 2 — Freeze clerk, train new customers for other permutations
#
# The clerk's slot-keys are now fixed reference points.  Each new
# customer only needs to learn: "for my input i, produce the query
# that matches the slot-key for the target slot."
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 2 — Freeze clerk, train new customers")
print("="*60)

for param in model.clerk.parameters():
    param.requires_grad = False

print("  Clerk slot-keys (frozen reference vocabulary):")
with torch.no_grad():
    for i in range(N_SLOTS):
        key = model.clerk.slot_keys.weight[i]
        print(f"    slot {i}: norm={key.norm():.3f}  first4={key[:4].tolist()}")


def train_new_customer(label, perm):
    print(f"\n--- {label} | perm={perm} ---")
    model.customer = CustomerModel().to(device)
    cust_opt = optim.Adam(model.customer.parameters(), lr=1e-3)

    ds_train  = PermDataset(8000, perm, seed=2)
    ds_val    = PermDataset(2000, perm, seed=3)
    ldr_train = DataLoader(ds_train, batch_size=64, shuffle=True)
    ldr_val   = DataLoader(ds_val,   batch_size=64, shuffle=False)

    best_val = float('inf')
    for epoch in range(20):
        tr = train_epoch(model, ldr_train, cust_opt)
        va = eval_epoch(model, ldr_val)
        if va < best_val:
            best_val = va
        print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

    sanity_check(model, label, perm)
    return best_val


# All 6 possible permutations of 3 slots
all_perms = {
    "Customer_A (0->a, 1->b, 2->c)": [0, 1, 2],
    "Customer_B (0->b, 1->c, 2->a)": [1, 2, 0],
    "Customer_C (0->c, 1->a, 2->b)": [2, 0, 1],
    "Customer_D (0->a, 1->c, 2->b)": [0, 2, 1],
    "Customer_E (0->b, 1->a, 2->c)": [1, 0, 2],
    "Customer_F (0->c, 1->b, 2->a)": [2, 1, 0],
}

results = {label: train_new_customer(label, perm) for label, perm in all_perms.items()}


# -------------------------------------------------------------------
# Show alignment: what slot-key does each customer query match?
# -------------------------------------------------------------------

print("\n" + "="*60)
print("QUERY ALIGNMENT (what each customer's query points to)")
print("="*60)

with torch.no_grad():
    slot_keys = model.clerk.slot_keys.weight   # [N_SLOTS, key_dim]
    slot_keys_norm = slot_keys / slot_keys.norm(dim=-1, keepdim=True)
    names = ['a', 'b', 'c']

    # Re-train is done; model.customer is the last one (Customer_F).
    # Instead show the slot-key cosine self-similarity to confirm orthogonality.
    print("\n  Clerk slot-key cosine similarities (should be low — near-orthogonal):")
    for i in range(N_SLOTS):
        for j in range(i + 1, N_SLOTS):
            cos = (slot_keys_norm[i] @ slot_keys_norm[j]).item()
            print(f"    slot {names[i]} vs slot {names[j]}: cosine={cos:.4f}")


# -------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
for label, mse in results.items():
    mark = " <- never seen in Phase 1" if label not in ["Customer_A (0->a, 1->b, 2->c)"] else ""
    print(f"  {label}: best val MSE = {mse:.4f}{mark}")

print()
print("  The clerk's slot-keys are the universal interface.")
print("  Each customer is independently trained to map its inputs")
print("  to the matching slot-key — no fusion state, no coupling.")
print("  Any input modality can be plugged in as the customer.")
