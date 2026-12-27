"""Détection de lésions cutanées suspectes : données, modèle, entraînement, évaluation."""
import io
import os
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ---------------------------------------------------------------- questionnaire
# Dans PAD-UFES-20, l'absence de réponse peut trahir le diagnostic :
# - sexe, tabac, antécédents : vides pour 66,5 % des lésions non malignes, jamais pour
#   les malignes. Ces questions ne sont pas utilisées.
# - « a grossi » et « a changé » : vides pour 32 % des malignes, contre 4 % des autres.
#   Exclues ici. experiences/questionnaire.py compare avec une case vide lue comme « non ».
QUESTIONS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]
A_RISQUE = ("grew", "changed")
REGIONS = ["FACE", "SCALP", "NOSE", "LIP", "EAR", "NECK", "CHEST", "ABDOMEN", "BACK",
           "ARM", "FOREARM", "HAND", "THIGH", "SHIN", "FOOT"]
MALIGNANT = {"BCC", "SCC", "MEL"}   # ACK (pré-cancer), NEV et SEK : non malins
QDIM = 2 * len(QUESTIONS) + len(REGIONS) + 2
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def encode_questionnaire(df, exclure=()):
    """Un vecteur par lésion. Une question sans réponse, ou exclue, est codée par des zéros."""
    cols = []
    for q in QUESTIONS:
        v = df[q].astype(str).str.strip().str.lower()
        garde = q not in exclure
        cols += [garde & v.isin(["true", "1", "1.0"]), garde & v.isin(["false", "0", "0.0"])]
    region = df["region"].astype(str).str.strip().str.upper()
    cols += [region == r for r in REGIONS]
    age = pd.to_numeric(df["age"], errors="coerce")
    cols += [((age - 50) / 20).fillna(0), age.notna()]
    return np.stack([np.asarray(c, dtype=np.float32) for c in cols], axis=1)


# ---------------------------------------------------------------------- données
def find_files(root="/kaggle/input"):
    """Repère les jeux de données sans parcourir les 400 000 images d'ISIC."""
    isic, pad = None, None
    for d, sub, files in os.walk(root):
        if "train-image.hdf5" in files and "train-metadata.csv" in files:
            isic = Path(d)
        if "metadata.csv" in files:
            head = pd.read_csv(Path(d) / "metadata.csv", nrows=1)
            if {"img_id", "diagnostic", "patient_id"} <= set(head.columns):
                pad = Path(d)
        sub[:] = [s for s in sub if s not in ("train-image", "image")]
    return isic, pad


def unzip_pad(root="/kaggle/input", dest="/tmp/pad"):
    """Décompresse PAD-UFES-20 s'il est fourni en .zip, y compris les .zip qu'il contient."""
    todo = []
    for d, sub, files in os.walk(root):
        todo += [Path(d) / f for f in files if f.lower().endswith(".zip") and "pad" in f.lower()]
        sub[:] = [s for s in sub if s not in ("train-image", "image")]
    for z in todo:
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
    for z in list(Path(dest).rglob("*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent)
        z.unlink()
    return find_files(dest)[1]


def load_isic(folder):
    df = pd.read_csv(Path(folder) / "train-metadata.csv", low_memory=False)
    return pd.DataFrame({"image": df["isic_id"], "patient": df["patient_id"].astype(str),
                         "y": df["target"].astype(int)})


SUPPLEMENT = "https://isic-archive.s3.amazonaws.com/challenges/2024/ISIC_2024_Training_Supplement.csv"


def classes_isic(folder, ids):
    """0 : non malin, 1 : autre cancer, 2 : mélanome, d'après le diagnostic détaillé d'ISIC 2024."""
    fichier = Path(folder) / "train-metadata.csv"
    if "iddx_full" not in pd.read_csv(fichier, nrows=0).columns:
        fichier = SUPPLEMENT      # même information, dans le fichier officiel d'ISIC
    nom = pd.read_csv(fichier, usecols=["isic_id", "iddx_full"]).set_index("isic_id").iddx_full
    nom = nom.reindex(ids).fillna("").astype(str)
    return np.where(nom.str.contains("(Melanoma)", regex=False), 2, nom.str.startswith("Malignant").astype(int))


def deux_scores(z):
    """Des 3 sorties (non malin, autre cancer, mélanome) à deux scores : « cancer » et « mélanome »."""
    z = np.asarray(z)
    return np.logaddexp(z[:, 1], z[:, 2]) - z[:, 0], z[:, 2] - np.logaddexp(z[:, 0], z[:, 1])


def load_pad(folder):
    folder = Path(folder)
    df = pd.read_csv(folder / "metadata.csv")
    paths = {p.name: str(p) for p in folder.rglob("*.png")}
    df["image"] = df["img_id"].map(paths)
    missing = int(df["image"].isna().sum())
    if missing:
        raise FileNotFoundError(f"{missing} images de PAD-UFES-20 introuvables dans {folder}")
    df["patient"] = df["patient_id"].astype(str)
    df["y"] = df["diagnostic"].isin(MALIGNANT).astype(int)
    return df.reset_index(drop=True)


def split_by_patient(df, n_splits, seed=0):
    """Découpage où aucun patient n'est à la fois dans l'entraînement et le test."""
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(cv.split(df, df["y"], df["patient"]))


def cache_images(paths, size=256):
    """Réduit les grandes photos une seule fois : l'entraînement est bien plus rapide."""
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            s = min(im.size)
            left, top = (im.width - s) // 2, (im.height - s) // 2
            out[i] = np.asarray(im.resize((size, size), Image.BILINEAR,
                                          box=(left, top, left + s, top + s)))
    return out


def make_transform(size, train):
    ops = [T.Resize((size, size))]
    if train:
        ops = [T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
               T.RandomVerticalFlip(), T.RandomRotation(30),
               T.ColorJitter(0.2, 0.2, 0.2, 0.03),
               T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])


class LesionDataset(Dataset):
    """`source` : chemin du fichier HDF5 (ISIC) ou tableau d'images réduites (PAD)."""

    def __init__(self, source, keys, y, quest=None, size=160, train=False):
        self.source, self.keys, self.y = source, np.asarray(keys), np.asarray(y)
        self.quest, self.train = quest, train
        self.tf, self.h5 = make_transform(size, train), None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        key = self.keys[i]
        if isinstance(self.source, np.ndarray):
            img = Image.fromarray(self.source[key])
        else:
            if self.h5 is None:   # ouvert une fois par processus
                self.h5 = h5py.File(self.source, "r")
            img = Image.open(io.BytesIO(self.h5[key][()])).convert("RGB")
        q = torch.zeros(QDIM) if self.quest is None else torch.from_numpy(self.quest[i])
        return self.tf(img), q, torch.tensor(float(self.y[i]))


# ----------------------------------------------------------------------- modèle
class DermNet(nn.Module):
    """Réseau d'images, avec ou sans questionnaire. `sorties` : 1 score, ou un score par classe."""

    def __init__(self, arch="resnet50", pretrained=True, use_quest=False, sorties=1):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
        self.use_quest = use_quest
        self.drop = nn.Dropout(0.3)
        self.quest = nn.Sequential(nn.Linear(QDIM, 32), nn.ReLU()) if use_quest else None
        self.head = nn.Linear(self.backbone.num_features + (32 if use_quest else 0), sorties)

    def forward(self, x, q):
        f = self.backbone(x)
        if self.use_quest:
            # Questionnaire parfois effacé : l'appli doit marcher même sans réponses.
            if self.training:
                q = q * (torch.rand(len(q), 1, device=q.device) > 0.2)
            f = torch.cat([f, self.quest(q)], dim=1)
        return self.head(self.drop(f)).squeeze(1)      # sans effet s'il y a plusieurs sorties


def loader(ds, bs, shuffle=False, workers=4):
    return DataLoader(ds, bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      drop_last=shuffle and len(ds) > bs)


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    out = []
    for x, q, _ in dl:
        with torch.autocast(device, enabled=device == "cuda"):
            out.append(model(x.to(device), q.to(device)).float().cpu())
    return torch.cat(out).numpy()


def fit(model, epoch_loader, val_dl, y_val, epochs, lr, device, pos_weight=1.0, lr_neuf=None, note=roc_auc_score):
    """Entraîne et garde l'époque qui a la meilleure AUC de validation.

    lr : vitesse du réseau d'images, déjà entraîné. lr_neuf : vitesse des couches qui partent
    de zéro (questionnaire et décision). À la même vitesse lente, elles n'auraient pas le temps
    d'apprendre, et le questionnaire serait presque ignoré.
    val_dl=None : pas de validation, on garde la dernière époque. note : qualité à maximiser.
    """
    model.to(device)
    image = {id(p) for p in model.backbone.parameters()}
    opt = torch.optim.AdamW([
        {"params": list(model.backbone.parameters()), "lr": lr},
        {"params": [p for p in model.parameters() if id(p) not in image], "lr": lr_neuf or lr}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    if model.head.out_features == 1:
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight), device=device))
    else:
        loss_fn = lambda z, y: nn.functional.cross_entropy(z, y.long())
    best, state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        total, n = 0.0, 0
        for x, q, y in epoch_loader(ep):
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x.to(device), q.to(device)), y.to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n = total + loss.item() * len(y), n + len(y)
        sched.step()
        if val_dl is None:
            history.append({"epoque": ep + 1, "perte": total / n})
            continue
        auc = note(y_val, predict(model, val_dl, device))
        history.append({"epoque": ep + 1, "perte": total / n, "auc_val": auc})
        print(f"  époque {ep + 1}/{epochs}  perte {total / n:.3f}  AUC validation {auc:.3f}")
        if auc > best:
            best = auc
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    return history


# ------------------------------------------------------------------- évaluation
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_calibration(logits, y):
    """Calibration de Platt : probabilité = sigmoïde(a * logit + b)."""
    lr = LogisticRegression(C=1e3).fit(np.asarray(logits).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def threshold_at_specificity(y, p, spec=0.90):
    """Seuil au-dessus duquel une lésion est dite suspecte, choisi sur la validation."""
    return float(np.quantile(p[np.asarray(y) == 0], spec, method="higher"))


def calibration_error(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean()
                     for k in np.unique(b)))


def metrics(y, p, suspect):
    y, p, suspect = np.asarray(y), np.asarray(p), np.asarray(suspect).astype(bool)
    return {"AUC": roc_auc_score(y, p), "sensibilité": suspect[y == 1].mean(),
            "spécificité": (~suspect[y == 0]).mean()}


def bootstrap(y, patients, fn, n=1000, seed=0):
    """Intervalle à 95 % en retirant au sort des patients, et non des images."""
    y, rng = np.asarray(y), np.random.default_rng(seed)
    groups = list(pd.Series(np.arange(len(y))).groupby(np.asarray(patients)).indices.values())
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        if 0 < y[idx].sum() < len(idx):
            vals.append(fn(idx))
    return np.percentile(vals, [2.5, 97.5], axis=0)


def summary(name, y, p, suspect, patients, n=1000):
    y, p, suspect = np.asarray(y), np.asarray(p), np.asarray(suspect)
    m = metrics(y, p, suspect)
    ci = bootstrap(y, patients, lambda i: list(metrics(y[i], p[i], suspect[i]).values()), n)
    row = {"modèle": name}
    for j, (k, v) in enumerate(m.items()):
        row[k] = f"{v:.3f} [{ci[0][j]:.3f} ; {ci[1][j]:.3f}]"
    return row
