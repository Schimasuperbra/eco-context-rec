"""Optional masked-set refit. Published analyses start from the supplied vector exports."""
from __future__ import annotations

import random
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from corpus import CommunityDataset
from runtime import DATA, output, write_json
from torch.utils.data import DataLoader, Subset

EMBEDDING_WIDTH = 128
LATENT_WIDTH = 64
N_INDUCING = 16
N_HEADS = 4
MASK_RATE = 0.15
N_NEG = 4096
BATCH = 64
LR = 0.001
MIN_SPP = 3


class StructuredSpeciesEmbedding(nn.Module):
    def __init__(
        self, n_species, n_genus, n_family, d=EMBEDDING_WIDTH, lam_genus=0.001, lam_species=0.01
    ):
        super().__init__()
        self.fam = nn.Embedding(n_family, d)
        self.gen = nn.Embedding(n_genus, d)
        self.res = nn.Embedding(n_species, d)
        nn.init.normal_(self.fam.weight, std=0.1)
        nn.init.normal_(self.gen.weight, std=0.1)
        nn.init.zeros_(self.res.weight)
        (self.lam_genus, self.lam_species) = (lam_genus, lam_species)
        self.register_buffer("sp2gen", torch.zeros(n_species, dtype=torch.long))
        self.register_buffer("sp2fam", torch.zeros(n_species, dtype=torch.long))
        self.register_buffer("rarity", torch.ones(n_species))

    def set_maps(self, sp2gen, sp2fam, rarity):
        self.sp2gen.copy_(torch.as_tensor(sp2gen, dtype=torch.long))
        self.sp2fam.copy_(torch.as_tensor(sp2fam, dtype=torch.long))
        self.rarity.copy_(torch.as_tensor(rarity, dtype=torch.float))

    def embed(self, species_ids):
        g = self.sp2gen[species_ids]
        f = self.sp2fam[species_ids]
        e = self.fam(f) + self.gen(g) + self.res(species_ids)
        return F.normalize(e, dim=-1)

    def all_embeddings(self):
        idx = torch.arange(self.res.num_embeddings, device=self.res.weight.device)
        return self.embed(idx)

    def shrink_loss(self):
        l_g = self.lam_genus * self.gen.weight.pow(2).sum(-1).mean()
        w = self.rarity.unsqueeze(-1)
        l_s = self.lam_species * (w * self.res.weight.pow(2)).sum(-1).mean()
        return l_g + l_s


class MAB(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, q, k, key_padding_mask=None):
        (a, _) = self.attn(q, k, k, key_padding_mask=key_padding_mask)
        h = self.ln1(q + a)
        return self.ln2(h + self.ff(h))


class ISAB(nn.Module):
    def __init__(self, d, n_heads, m):
        super().__init__()
        self.I = nn.Parameter(torch.randn(1, m, d))
        self.mab1 = MAB(d, n_heads)
        self.mab2 = MAB(d, n_heads)

    def forward(self, x, key_padding_mask=None):
        B = x.size(0)
        I = self.I.expand(B, -1, -1)
        h = self.mab1(I, x, key_padding_mask=key_padding_mask)
        return self.mab2(x, h)


class PMA(nn.Module):
    def __init__(self, d, n_heads, k=1):
        super().__init__()
        self.S = nn.Parameter(torch.randn(1, k, d))
        self.mab = MAB(d, n_heads)

    def forward(self, x, key_padding_mask=None):
        B = x.size(0)
        S = self.S.expand(B, -1, -1)
        return self.mab(S, x, key_padding_mask=key_padding_mask)


class SetEncoder(nn.Module):
    def __init__(self, d=EMBEDDING_WIDTH, d_z=LATENT_WIDTH, n_heads=N_HEADS, m=N_INDUCING):
        super().__init__()
        self.isab1 = ISAB(d, n_heads, m)
        self.isab2 = ISAB(d, n_heads, m)
        self.pma = PMA(d, n_heads, k=1)
        self.to_stats = nn.Linear(d, 2 * d_z)

    def forward(self, tokens, mask):
        kpm = ~mask
        h = self.isab1(tokens, key_padding_mask=kpm)
        h = self.isab2(h, key_padding_mask=kpm)
        pooled = self.pma(h, key_padding_mask=kpm).squeeze(1)
        (mu, logsig) = self.to_stats(pooled).chunk(2, dim=-1)
        return (mu, logsig)


def collate(batch, mask_rate=MASK_RATE):
    """Pad variable-length sets, then mask random species for prediction."""
    maxn = max((len(b) for b in batch))
    B = len(batch)
    ids = np.zeros((B, maxn), dtype=np.int64)
    valid = np.zeros((B, maxn), dtype=bool)
    target = np.full((B, maxn), -1, dtype=np.int64)
    for (i, s) in enumerate(batch):
        n = len(s)
        ids[i, :n] = s
        valid[i, :n] = True
        k = max(1, int(round(n * mask_rate)))
        midx = np.random.choice(n, size=k, replace=False)
        target[i, midx] = s[midx]
        valid[i, midx] = False
    return (torch.from_numpy(ids), torch.from_numpy(valid), torch.from_numpy(target))


TEMP = 14.0
LABEL_SMOOTH = 0.0


def sampled_softmax_loss(
    z,
    target_ids,
    emb: StructuredSpeciesEmbedding,
    proj,
    n_neg=N_NEG,
    temp=TEMP,
    label_smooth=LABEL_SMOOTH,
):
    """Score each masked species against sampled alternatives, ignoring collisions."""
    device = z.device
    n_species = emb.res.num_embeddings
    q = proj(z)
    q = F.normalize(q, dim=-1)
    pos_e = emb.embed(target_ids)
    neg_ids = torch.randint(0, n_species, (n_neg,), device=device)
    neg_e = emb.embed(neg_ids)
    pos_score = (q * pos_e).sum(-1, keepdim=True)
    neg_score = q @ neg_e.t()
    clash = neg_ids.unsqueeze(0) == target_ids.unsqueeze(1)
    neg_score = neg_score.masked_fill(clash, float("-inf"))
    logits = torch.cat([pos_score, neg_score], dim=-1) * temp
    labels = torch.zeros(q.size(0), dtype=torch.long, device=device)
    return F.cross_entropy(logits, labels, label_smoothing=label_smooth)


def seed_worker(worker_id, seed):
    np.random.seed(seed + worker_id + 1)
    random.seed(seed + worker_id + 1)


def run(heldout=False, device="cpu", seed=0, epochs=10, workers=2, limit=0, root=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tag = "spatial" if heldout else "full"
    if limit:
        tag += "_subset_" + str(limit)
    folder = output(f"refit/embeddings/{tag}_seed{seed}_epochs{epochs}")
    if any(folder.iterdir()):
        raise FileExistsError("Output already exists. Choose a new --out directory.")
    root = root or DATA / "embeddings"
    vocab = pd.read_parquet(root / "vocab.parquet")
    vocab = vocab.sort_values("species_id").reset_index(drop=True)
    for col in ("family_id", "genus_id"):
        if (vocab[col] == -1).any():
            new_id = int(vocab[col].max()) + 1
            vocab.loc[vocab[col] == -1, col] = new_id
    n_species = int(vocab["species_id"].max()) + 1
    n_genus = int(vocab["genus_id"].max()) + 1
    n_family = int(vocab["family_id"].max()) + 1
    emb = StructuredSpeciesEmbedding(n_species, n_genus, n_family).to(device)
    emb.set_maps(vocab["genus_id"].values, vocab["family_id"].values, vocab["rarity"].values)
    enc = SetEncoder().to(device)
    proj = nn.Linear(LATENT_WIDTH, EMBEDDING_WIDTH).to(device)
    trainable = [
        p
        for p in list(emb.parameters()) + list(enc.parameters()) + list(proj.parameters())
        if p.requires_grad
    ]
    opt = torch.optim.AdamW(trainable, lr=LR)

    ds = CommunityDataset(heldout, MIN_SPP, root)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    print(f"Training on {len(ds):,} sets")
    generator = torch.Generator().manual_seed(seed)
    dl = DataLoader(
        ds,
        batch_size=BATCH,
        shuffle=True,
        collate_fn=collate,
        num_workers=workers,
        generator=generator,
        worker_init_fn=partial(seed_worker, seed=seed),
    )
    history = []
    for ep in range(epochs):
        emb.train()
        enc.train()
        tot = 0.0
        nb = 0
        for (ids, valid, target) in dl:
            (ids, valid, target) = (ids.to(device), valid.to(device), target.to(device))
            tokens = emb.embed(ids)
            (mu, logsig) = enc(tokens, valid)
            z = mu + torch.randn_like(mu) * logsig.exp()
            tmask = target >= 0
            if tmask.sum() == 0:
                continue
            bidx = tmask.nonzero(as_tuple=True)[0]
            z_rep = z[bidx]
            tids = target[tmask]
            kl = (-0.5 * (1 + 2 * logsig - mu.pow(2) - (2 * logsig).exp())).sum(-1).mean()
            recon = sampled_softmax_loss(z_rep, tids, emb, proj)
            loss = recon + 0.001 * kl + emb.shrink_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        print(f"[epoch {ep}] loss={tot / max(nb, 1):.4f}", flush=True)

        history.append(dict(epoch=ep + 1, loss=tot / max(nb, 1)))
    emb.eval()
    with torch.no_grad():
        exports = emb.all_embeddings().cpu().numpy()
    if not np.isfinite(exports).all():
        raise FloatingPointError("Non-finite embedding export")
    np.save(folder / "embeddings.npy", exports)
    vocab[["species", "species_id", "genus", "family"]].to_parquet(
        folder / "index.parquet", index=False
    )
    torch.save(
        dict(emb=emb.state_dict(), enc=enc.state_dict(), proj=proj.state_dict()),
        folder / "model.pt",
    )
    write_json(
        folder / "settings.json",
        dict(
            seed=seed,
            heldout=heldout,
            workers=workers,
            epochs=epochs,
            n_training_contexts=len(ds),
            limit=limit,
            device=device,
            history=history,
        ),
    )
    print(folder)
