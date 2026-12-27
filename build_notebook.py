"""Fabrique 01_baseline.ipynb, autonome pour Kaggle, à partir de derm.py."""
from pathlib import Path
import nbformat as nbf

here = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Détection de lésions cutanées suspectes : premier modèle

**Question :** sur des photos de smartphone, un questionnaire améliore-t-il la détection des lésions malignes ?

1. Pré-entraînement d'un ResNet-50 sur ISIC 2024.
2. Adaptation aux photos de smartphone de PAD-UFES-20.
3. Comparaison de trois modèles : image seule, questionnaire seul, image + questionnaire.

**Avant de lancer, dans le panneau de droite de Kaggle :**
- *Accelerator* : GPU ;
- *Internet* : activé (pour les poids pré-entraînés) ;
- *Add Input* : la compétition **ISIC 2024 - Skin Cancer Detection with 3D-TBP** (accepter ses règles) et un jeu contenant **PAD-UFES-20**.

Projet de recherche : ce modèle ne pose pas de diagnostic."""),
code("%%writefile derm.py\n" + (here / "derm.py").read_text()),
code("""import os, json, random
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import derm as d

ROOT = os.environ.get("DERM_ROOT", "/kaggle/input")
RAPIDE = os.environ.get("DERM_FAST") == "1"      # essai technique, résultats sans valeur
ARCH = "resnet18" if RAPIDE else "resnet50"
EPOQUES_ISIC, EPOQUES_PAD = (1, 1) if RAPIDE else (6, 10)
N_BENINS = 300 if RAPIDE else 10_000             # cas bénins retirés au sort à chaque époque
REPETE_MALINS = 1 if RAPIDE else 5               # passages de chaque cas malin par époque
TAILLE_ISIC, TAILLE_PAD = (64, 64) if RAPIDE else (160, 224)
PLIS, BS = (2, 32) if RAPIDE else (5, 64)
BOOT = 100 if RAPIDE else 1000

random.seed(0); np.random.seed(0); torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
assert RAPIDE or device == "cuda", "Active le GPU dans les réglages du notebook."
isic_dir, pad_dir = d.find_files(ROOT)
if pad_dir is None:
    print("Recherche d'un .zip de PAD-UFES-20...")
    pad_dir = d.unzip_pad(ROOT)
print("GPU :", device, "| ISIC :", isic_dir, "| PAD :", pad_dir)
assert isic_dir and pad_dir, "Jeu de données manquant : voir la première cellule." """),
md("## 1. Pré-entraînement sur ISIC 2024\n\nLes patients sont séparés entre entraînement, validation et test. Les cas malins étant très rares (environ 0,1 %), chaque époque utilise tous les cas malins et un tirage de cas bénins."),
code("""isic = d.load_isic(isic_dir)
plis = d.split_by_patient(isic, 5)
i_test, i_val = plis[0][1], plis[1][1]
i_train = np.setdiff1d(np.arange(len(isic)), np.r_[i_test, i_val])
y = isic.y.to_numpy()
for nom, i in [("entraînement", i_train), ("validation", i_val), ("test", i_test)]:
    print(f"{nom:13s} {len(i):7d} images  {y[i].sum():4d} malignes  {isic.patient[i].nunique():5d} patients")

h5 = str(isic_dir / "train-image.hdf5")
def jeu_isic(i, train=False):
    return d.LesionDataset(h5, isic.image.to_numpy()[i], y[i], size=TAILLE_ISIC, train=train)

rng = np.random.default_rng(0)
pos, neg = i_train[y[i_train] == 1], i_train[y[i_train] == 0]
def epoque_isic(ep):
    tirage = rng.choice(neg, min(N_BENINS, len(neg)), replace=False)
    return d.loader(jeu_isic(np.r_[np.repeat(pos, REPETE_MALINS), tirage], True), BS, shuffle=True)

# Validation : tous les cas malins et 10 000 cas bénins au plus (l'AUC reste non biaisée).
v_neg = i_val[y[i_val] == 0]
i_val_r = np.r_[i_val[y[i_val] == 1], rng.choice(v_neg, min(N_BENINS, len(v_neg)), replace=False)]

modele = d.DermNet(ARCH, pretrained=not RAPIDE)
val_dl = d.loader(jeu_isic(i_val_r), 256)
d.fit(modele, epoque_isic, val_dl, y[i_val_r], EPOQUES_ISIC, 3e-4, device)
torch.save(modele.backbone.state_dict(), "backbone_isic.pt")"""),
code("""seuil = d.threshold_at_specificity(y[i_val_r], d.predict(modele, val_dl, device))
z = d.predict(modele, d.loader(jeu_isic(i_test), 256), device)
res_isic = pd.DataFrame([d.summary("ISIC 2024, image seule", y[i_test], z, z > seuil,
                                   isic.patient[i_test], BOOT)])
res_isic"""),
md("## 2. Photos de smartphone : PAD-UFES-20\n\nMalin : carcinome basocellulaire (BCC), carcinome épidermoïde (SCC), mélanome (MEL). La kératose actinique (ACK) est un pré-cancer : elle est comptée comme non maligne ici."),
code("""pad = d.load_pad(pad_dir)
yp = pad.y.to_numpy()
print(len(pad), "images |", pad.patient.nunique(), "patients |", yp.sum(), "malignes")
print(pad.diagnostic.value_counts().to_dict())

# Une question laissée vide surtout chez les cas bénins trahirait la réponse : on le vérifie.
def sans_reponse(c):
    return pad[c].isna() | pad[c].astype(str).str.upper().isin(["UNK", "NAN"])
colonnes = [c for c in d.QUESTIONS + ["region", "age", "gender", "smoke", "skin_cancer_history"] if c in pad]
pd.DataFrame({c: sans_reponse(c).groupby(yp).mean() for c in colonnes}).T.rename(
    columns={0: "sans réponse (bénin)", 1: "sans réponse (malin)"}).round(3)"""),
md("## 3. Validation croisée par patient\n\nChaque image est prédite une fois par un modèle qui n'a jamais vu ce patient. Dans chaque pli, une partie de l'entraînement sert de validation pour choisir l'époque, calibrer les probabilités et fixer le seuil à 90 % de spécificité."),
code("""images = d.cache_images(pad.image.tolist())
# « A grossi » et « a changé » sont vides surtout chez les cas malins : le modèle pourrait
# reconnaître un cancer au silence du patient. Le résultat principal s'en passe donc.
Q_TOUT, Q = d.encode_questionnaire(pad), d.encode_questionnaire(pad, exclure=d.A_RISQUE)
NOMS = ["Questionnaire seul", "Image seule", "Image + questionnaire", "Image + toutes les questions"]
proba = {n: np.full(len(pad), np.nan) for n in NOMS}
suspect = {n: np.zeros(len(pad), dtype=bool) for n in NOMS}

def jeu_pad(i, train=False, q=Q):
    return d.LesionDataset(images, i, yp[i], q[i], TAILLE_PAD, train)

def enregistre(nom, z_val, i_va, z_te, i_te):
    a, b = d.fit_calibration(z_val, yp[i_va])
    p_val, p_te = d.sigmoid(a * z_val + b), d.sigmoid(a * z_te + b)
    proba[nom][i_te] = p_te
    suspect[nom][i_te] = p_te > d.threshold_at_specificity(yp[i_va], p_val)

for pli, (i_app, i_te) in enumerate(d.split_by_patient(pad, PLIS)):
    sous = pad.iloc[i_app].reset_index(drop=True)
    a, b = d.split_by_patient(sous, 5, seed=1)[0]
    i_tr, i_va = i_app[a], i_app[b]
    lr = LogisticRegression(max_iter=2000).fit(Q[i_tr], yp[i_tr])
    enregistre(NOMS[0], lr.decision_function(Q[i_va]), i_va, lr.decision_function(Q[i_te]), i_te)
    for nom, avec_q, q in [(NOMS[1], False, Q), (NOMS[2], True, Q), (NOMS[3], True, Q_TOUT)]:
        print(f"Pli {pli + 1}/{PLIS} : {nom}")
        torch.manual_seed(pli)
        m = d.DermNet(ARCH, pretrained=False, use_quest=avec_q)
        m.backbone.load_state_dict(torch.load("backbone_isic.pt"))
        va = d.loader(jeu_pad(i_va, q=q), 128)
        d.fit(m, lambda ep: d.loader(jeu_pad(i_tr, True, q), BS, shuffle=True),
              va, yp[i_va], EPOQUES_PAD, 1e-4, device, lr_neuf=3e-3)
        enregistre(nom, d.predict(m, va, device), i_va,
                   d.predict(m, d.loader(jeu_pad(i_te, q=q), 128), device), i_te)"""),
md("## 4. Résultats\n\n- **AUC** : probabilité de classer une lésion maligne au-dessus d'une non maligne.\n- **Sensibilité** : part des lésions malignes signalées comme suspectes.\n- **Spécificité** : part des lésions non malignes correctement écartées.\n- **Erreur de calibration** : écart moyen entre probabilité annoncée et fréquence observée.\n\nIntervalles à 95 % entre crochets, obtenus en retirant les patients au sort."),
code("""res = pd.DataFrame([{**d.summary(n, yp, proba[n], suspect[n], pad.patient, BOOT),
                     "erreur de calibration": round(d.calibration_error(yp, proba[n]), 3)} for n in NOMS])
res"""),
code("""from sklearn.metrics import roc_auc_score
def compare(titre, a, b):
    gain = lambda i: roc_auc_score(yp[i], proba[a][i]) - roc_auc_score(yp[i], proba[b][i])
    bas, haut = d.bootstrap(yp, pad.patient, gain, BOOT)
    print(f"{titre} : {gain(np.arange(len(pad))):+.3f} [{bas:+.3f} ; {haut:+.3f}]",
          "gain établi" if bas > 0 else "perte établie" if haut < 0 else "pas de différence établie")
compare("Apport du questionnaire (résultat principal)", NOMS[2], NOMS[1])
compare("Ajout de « a grossi » et « a changé » (réponses manquantes à risque)", NOMS[3], NOMS[2])"""),
code("""# Le questionnaire ajoute-t-il quelque chose au score de la photo ? Test simple, sans réentraîner :
# une régression logistique reçoit le score de la photo et les réponses, en validation croisée par patient.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
Q_complet = d.encode_questionnaire(pad)
Q_propre = Q_complet.copy(); Q_propre[:, [2, 3, 6, 7]] = 0          # sans « a grossi » ni « a changé »
silence = np.stack([sans_reponse("grew"), sans_reponse("changed")], 1).astype(float)
p_img = np.clip(proba["Image seule"], 1e-6, 1 - 1e-6)
z_img = np.log(p_img / (1 - p_img))[:, None]
def croise(X):
    p = np.zeros(len(pad))
    for tr, te in d.split_by_patient(pad, PLIS):
        p[te] = LogisticRegression(max_iter=5000).fit(X[tr], yp[tr]).predict_proba(X[te])[:, 1]
    return p
essais = {"Photo": croise(z_img), "Silence seul (grossi, changé)": croise(silence),
          "Réponses propres": croise(Q_propre), "Toutes les réponses": croise(Q_complet),
          "Photo + réponses propres": croise(np.hstack([z_img, Q_propre])),
          "Photo + toutes les réponses": croise(np.hstack([z_img, Q_complet]))}
for nom, p in essais.items():
    f = lambda i: roc_auc_score(yp[i], p[i])
    g = lambda i: f(i) - roc_auc_score(yp[i], essais["Photo"][i])
    tous = np.arange(len(pad)); a, b = d.bootstrap(yp, pad.patient, f, BOOT); u, v = d.bootstrap(yp, pad.patient, g, BOOT)
    print(f"{nom:30s} AUC {f(tous):.3f} [{a:.3f} ; {b:.3f}]   écart avec la photo {g(tous):+.3f} [{u:+.3f} ; {v:+.3f}]")"""),
code("""# Le modèle « photo + réponses propres » rate-t-il moins de cancers, et de mélanomes ?
# La limite est choisie sur les patients d'entraînement de chaque pli : 90 % des lésions non malignes bien classées.
def alerte(X):
    s = np.zeros(len(pad), dtype=bool)
    for tr, te in d.split_by_patient(pad, PLIS):
        m = LogisticRegression(max_iter=5000).fit(X[tr], yp[tr])
        limite = d.threshold_at_specificity(yp[tr], m.predict_proba(X[tr])[:, 1])
        s[te] = m.predict_proba(X[te])[:, 1] > limite
    return s
sorties = {"Photo": alerte(z_img), "Photo + réponses propres": alerte(np.hstack([z_img, Q_propre]))}
for nom, s in sorties.items():
    print(f"{nom:26s} cancers repérés {s[yp == 1].mean():.3f}   fausses alertes {s[yp == 0].mean():.3f}")
    for t in ["MEL", "SCC", "BCC"]:
        k = (pad.diagnostic == t).to_numpy()
        print(f"    {t} : {int((~s[k]).sum())} ratés sur {int(k.sum())}")
s0, s1 = sorties.values()
ecart = lambda i: s1[i][yp[i] == 1].mean() - s0[i][yp[i] == 1].mean()
a, b = d.bootstrap(yp, pad.patient, ecart, BOOT)
print(f"Cancers repérés en plus : {ecart(np.arange(len(pad))):+.3f} [{a:+.3f} ; {b:+.3f}]")"""),
code("""# Quels cancers sont ratés ? Une liste de « ratés » par type, pour le modèle complet.
rates = pad.assign(rate=~suspect[NOMS[2]])[yp == 1].groupby("diagnostic").rate.agg(["size", "sum"])
print(rates.rename(columns={"size": "cas malins", "sum": "ratés"}))

# Couleur de peau (échelle de Fitzpatrick, de 1 très claire à 6 très foncée), si elle est connue.
if "fitspatrick" in pad:
    f = pd.to_numeric(pad.fitspatrick, errors="coerce")
    for nom, lo, hi in [("1-2", 1, 2), ("3-4", 3, 4), ("5-6", 5, 6)]:
        i = np.flatnonzero(f.between(lo, hi))
        s = suspect[NOMS[2]][i][yp[i] == 1]
        sens = f"{s.mean():.3f}" if len(s) >= 20 else "trop peu de cas malins"
        print(f"Peau {nom} : {len(i)} images, {len(s)} malignes, sensibilité : {sens}")"""),
code("""fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], color="0.7", lw=1, label="Calibration parfaite")
for n, c in zip(NOMS, ["#8c6bb1", "#2b7bba", "#d9622b", "#e8b28f"]):
    b = np.minimum((proba[n] * 10).astype(int), 9)
    k = [j for j in range(10) if (b == j).sum() >= 10]
    ax.plot([proba[n][b == j].mean() for j in k], [yp[b == j].mean() for j in k], "o-", color=c, label=n)
ax.set(xlabel="Probabilité annoncée", ylabel="Fréquence observée de lésions malignes", xlim=(0, 1), ylim=(0, 1))
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("calibration.png", dpi=200); plt.show()

res.to_csv("resultats_pad.csv", index=False); res_isic.to_csv("resultats_isic.csv", index=False)
pd.DataFrame({"img_id": pad.img_id, "patient": pad.patient, "y": yp,
              **{f"proba {n}": proba[n] for n in NOMS}}).to_csv("predictions_pad.csv", index=False)"""),
md("## Limites à garder en tête\n\n- PAD-UFES-20 ne contient qu'une cinquantaine de mélanomes : pas de conclusion fiable sur ce cancer en particulier.\n- Toutes les lésions malignes ont été biopsiées, contrairement à une partie des autres. Les réponses au questionnaire peuvent refléter ce tri médical, et leur gain serait alors surestimé pour le grand public.\n- Environ la moitié des lésions de PAD-UFES-20 sont malignes, bien plus que dans la vie réelle : les probabilités calibrées ici ne sont pas celles d'un utilisateur de l'appli."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02d}"
nbf.write(nb, here / "01_baseline.ipynb")
