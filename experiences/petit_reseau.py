"""Expériences répétées avec le petit réseau du cours, sur ISIC 2024.

Chaque expérience est refaite avec plusieurs découpages des patients, pour ne pas dépendre
d'un tirage chanceux. Usage : python petit_reseau.py DOSSIER_ISIC sortie.json
"""
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

DECOUPAGES, EPOQUES, TAILLE = 6, 20, 64


def charge(dossier):
    meta = pd.read_csv(Path(dossier) / "train-metadata.csv", low_memory=False)
    malins = meta[meta.target == 1]
    df = pd.concat([malins, meta[meta.target == 0].sample(3 * len(malins), random_state=0)]).reset_index(drop=True)
    with h5py.File(Path(dossier) / "train-image.hdf5") as f:
        X = np.stack([np.asarray(Image.open(io.BytesIO(f[i][()])).convert("RGB").resize((TAILLE, TAILLE)))
                      for i in df.isic_id])
    return df, torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255, torch.tensor(df.target.to_numpy()).float()


def reseau():
    def bloc(a, b, pool=True):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                             *([nn.MaxPool2d(2)] if pool else []))
    return nn.Sequential(bloc(3, 16), bloc(16, 32), bloc(32, 64), bloc(64, 128, False),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))


def augmente(x):
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))
    return (x * (1 + 0.3 * (torch.rand(len(x), 1, 1, 1) - 0.5))).clamp(0, 1)


def essai(args):
    """Un entraînement complet ; renvoie l'AUC sur des lésions jamais utilisées."""
    nom, graine, part = args
    torch.set_num_threads(1)
    x = X.mean(1, keepdim=True).expand(-1, 3, -1, -1).contiguous() if nom == "sans couleur" else X
    # « par image » : une même personne peut être à la fois dans l'entraînement et le test.
    groupes = np.arange(len(df)) if nom == "decoupage par image" else df.patient_id
    plis = [te for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=100 + graine).split(df, df.target, groupes)]
    i_te, i_va, i_tr = plis[0], plis[1], np.concatenate(plis[2:])
    if part < 1:      # on garde une partie des patients
        pat = df.patient_id.iloc[i_tr].unique()
        garde = np.random.default_rng(graine).permutation(pat)[:max(4, int(part * len(pat)))]
        i_tr = i_tr[df.patient_id.iloc[i_tr].isin(garde).to_numpy()]
    torch.manual_seed(graine)
    m = reseau()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)

    @torch.no_grad()
    def auc(i):
        m.eval()
        return roc_auc_score(Y[i], torch.cat([m(x[j])[:, 0] for j in torch.as_tensor(i).split(256)]))
    # Même nombre de corrections pour toutes les tailles : seule la quantité de données change.
    pas, best, state = max(1, 943 // 32), 0, None
    for _ in range(EPOQUES):
        m.train()
        for _ in range(pas):
            j = torch.as_tensor(i_tr)[torch.randint(len(i_tr), (32,))]
            xb = x[j] if nom == "sans augmentation" else augmente(x[j])
            perte = F.binary_cross_entropy_with_logits(m(xb)[:, 0], Y[j], pos_weight=torch.tensor(3.0))
            opt.zero_grad(); perte.backward(); opt.step()
        a = auc(i_va)
        if a > best:
            best, state = a, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    r = {"nom": nom, "part": part, "graine": graine, "n": len(i_tr), "auc": round(float(auc(i_te)), 4)}
    print(r, flush=True)
    return r


if __name__ == "__main__":
    df, X, Y = charge(sys.argv[1])
    torch.set_num_threads(1)
    taches = [("reference", g, p) for p in (1, .5, .25, .125, .0625) for g in range(DECOUPAGES)]
    taches += [(n, g, 1) for n in ("sans augmentation", "sans couleur", "decoupage par image") for g in range(DECOUPAGES)]
    with Pool(4) as p:
        res = list(p.imap_unordered(essai, taches, chunksize=1))
    Path(sys.argv[2]).write_text(json.dumps(sorted(res, key=lambda r: (r["nom"], -r["part"], r["graine"])), indent=0))
