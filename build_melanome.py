"""Fabrique 03_melanome.ipynb, autonome pour Kaggle, à partir de derm.py."""
from pathlib import Path
import nbformat as nbf

here = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Mieux repérer les mélanomes

Le premier modèle répond à une seule question : « est-ce un cancer ? ». Il a surtout vu des carcinomes, et il rate beaucoup de mélanomes.

**Question :** le réseau repère-t-il mieux les mélanomes si on lui apprend à les distinguer des autres cancers ?

| | Réseau A, l'ancien | Réseau B, le nouveau |
|---|---|---|
| Réponses possibles | cancer ou non | non malin, autre cancer, mélanome |
| Mélanomes de PAD-UFES-20 | vus 1 fois par époque | vus 5 fois par époque |

Tout le reste est identique : mêmes images, mêmes patients, même nombre d'époques.

**Critère fixé avant de voir les résultats.** On regarde l'AUC « mélanome contre lésion non maligne », photo et réponses réunies. B est déclaré meilleur seulement si l'intervalle à 95 % de l'écart B − A est entièrement au-dessus de 0. Les autres chiffres aident à comprendre, ils ne décident pas.

**Avant de lancer, dans le panneau de droite de Kaggle :**
- *Accelerator* : GPU ;
- *Internet* : activé ;
- *Add Input* : la compétition **ISIC 2024 - Skin Cancer Detection with 3D-TBP** et le jeu **PAD-UFES-20**, comme pour le premier notebook.

Le plus sûr est **Save Version > Save & Run All** : le calcul continue même si tu fermes la page.

Projet de recherche : ce modèle ne pose pas de diagnostic."""),
code("%%writefile derm.py\n" + (here / "derm.py").read_text()),
code("""import os, random, time
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import derm as d

ROOT = os.environ.get("DERM_ROOT", "/kaggle/input")
RAPIDE = os.environ.get("DERM_FAST") == "1"      # essai technique, résultats sans valeur
ARCH = "resnet18" if RAPIDE else "resnet50"
EPOQUES_ISIC, EPOQUES_PAD = (1, 1) if RAPIDE else (6, 10)
N_BENINS, REPETE_MALINS = (300, 1) if RAPIDE else (10_000, 5)
REPETE_MEL = 5                                   # réseau B : passages de chaque mélanome de PAD par époque
TAILLE_ISIC, TAILLE_PAD = (64, 64) if RAPIDE else (160, 224)
PLIS, BS, BOOT = (3, 32, 100) if RAPIDE else (5, 64, 1000)
GRAINES = 1 if RAPIDE else 3                     # chaque réseau est entraîné 3 fois, puis on fait la moyenne

random.seed(0); np.random.seed(0); torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
assert RAPIDE or device == "cuda", "Active le GPU dans les réglages du notebook."
isic_dir, pad_dir = d.find_files(ROOT)
if pad_dir is None:
    print("Recherche d'un .zip de PAD-UFES-20...")
    pad_dir = d.unzip_pad(ROOT)
print("GPU :", device, "| ISIC :", isic_dir, "| PAD :", pad_dir)
assert isic_dir and pad_dir, "Jeu de données manquant : voir la première cellule."
NOMS = {"A": "A, l'ancien", "B": "B, le nouveau"}"""),
md("""## 1. Les mélanomes d'ISIC 2024

Le fichier d'ISIC donne le diagnostic détaillé de chaque cancer. On range donc les images en trois classes : 0 non malin, 1 autre cancer, 2 mélanome. On attend **157 mélanomes** et **236 autres cancers**."""),
code("""isic = d.load_isic(isic_dir)
isic["classe"] = d.classes_isic(isic_dir, isic.image)
y, c = isic.y.to_numpy(), isic.classe.to_numpy()
assert ((c > 0) == (y == 1)).all(), "Diagnostic détaillé et étiquette malin/bénin en désaccord."
print({n: int((c == k).sum()) for k, n in enumerate(["non malin", "autre cancer", "mélanome"])})

plis_isic = d.split_by_patient(isic.assign(y=c), 5)
i_test, i_val = plis_isic[0][1], plis_isic[1][1]
i_train = np.setdiff1d(np.arange(len(isic)), np.r_[i_test, i_val])
for nom, i in [("entraînement", i_train), ("validation", i_val), ("test", i_test)]:
    print(f"{nom:13s} {len(i):7d} images  {(c[i] == 1).sum():4d} autres cancers  {(c[i] == 2).sum():4d} mélanomes")"""),
md("""## 2. Pré-entraînement des deux réseaux sur ISIC

A apprend « cancer ou non ». B apprend les trois classes. Les deux voient exactement les mêmes images.

On garde l'époque la meilleure sur la validation. Pour A, c'est l'AUC des cancers. Pour B, c'est la moyenne de l'AUC des cancers et de celle des mélanomes."""),
code("""h5 = str(isic_dir / "train-image.hdf5")
def jeu_isic(i, cible, train=False):
    return d.LesionDataset(h5, isic.image.to_numpy()[i], cible[i], size=TAILLE_ISIC, train=train)

pos, neg = i_train[c[i_train] > 0], i_train[c[i_train] == 0]
v_neg = i_val[c[i_val] == 0]
i_val_r = np.r_[i_val[c[i_val] > 0], np.random.default_rng(0).choice(v_neg, min(N_BENINS, len(v_neg)), replace=False)]

def auc_mel(classe, z):
    \"\"\"Mélanome contre non malin ; les autres cancers sont mis de côté.\"\"\"
    k = classe != 1
    return roc_auc_score(classe[k] == 2, z[k])

def scores(nom, z):
    \"\"\"(score cancer, score mélanome). A n'a qu'un score, il sert aux deux.\"\"\"
    return (z, z) if nom == "A" else d.deux_scores(z)

def note_b(classe, z):
    s_cancer, s_mel = d.deux_scores(z)
    return (roc_auc_score(classe > 0, s_cancer) + auc_mel(classe, s_mel)) / 2

lignes = []
for nom in "AB":
    print("Réseau", NOMS[nom])
    cible = y if nom == "A" else c
    tirages = np.random.default_rng(0)            # même tirage de cas bénins pour A et B
    def epoque(ep):
        t = tirages.choice(neg, min(N_BENINS, len(neg)), replace=False)
        return d.loader(jeu_isic(np.r_[np.repeat(pos, REPETE_MALINS), t], cible, True), BS, shuffle=True)
    torch.manual_seed(0)
    m = d.DermNet(ARCH, pretrained=not RAPIDE, sorties=1 if nom == "A" else 3)
    options = {} if nom == "A" else {"note": note_b}
    d.fit(m, epoque, d.loader(jeu_isic(i_val_r, cible), 256), cible[i_val_r], EPOQUES_ISIC, 3e-4, device, **options)
    torch.save(m.backbone.state_dict(), f"backbone_{nom}.pt")
    s_cancer, s_mel = scores(nom, d.predict(m, d.loader(jeu_isic(i_test, cible), 256), device))
    ct, gt = c[i_test], isic.patient.to_numpy()[i_test]
    f = lambda i: (roc_auc_score(ct[i] > 0, s_cancer[i]), auc_mel(ct[i], s_mel[i]) if (ct[i] == 2).any() else np.nan)
    v = f(np.arange(len(ct)))
    tir = d.bootstrap(ct > 0, gt, lambda i: f(i) if (ct[i] == 2).any() else v, BOOT)
    lignes.append({"réseau": NOMS[nom], **{t: f"{v[j]:.3f} [{tir[0][j]:.3f} ; {tir[1][j]:.3f}]" for j, t in enumerate(["AUC cancer", "AUC mélanome"])}})
res_isic = pd.DataFrame(lignes)
print("Test d'ISIC 2024"); print(res_isic.to_string(index=False))"""),
md("""## 3. Photos de smartphone : PAD-UFES-20

Chaque photo est jugée par des réseaux qui n'ont jamais vu ce patient. Chaque réseau est entraîné 3 fois avec un hasard différent, et on fait la moyenne : avec si peu de mélanomes, un seul entraînement serait trop dépendant de la chance.

Ici, on garde toujours la dernière époque. Avec une dizaine de mélanomes par groupe, choisir la meilleure époque reviendrait à choisir au hasard."""),
code("""pad = d.load_pad(pad_dir)
yp = pad.y.to_numpy()
cp = np.where(pad.diagnostic == "MEL", 2, yp)
mel = cp == 2
print(len(pad), "images |", pad.patient.nunique(), "patients |", pad.diagnostic.value_counts().to_dict())
images = d.cache_images(pad.image.tolist())
plis = d.split_by_patient(pad.assign(y=cp), PLIS)
print("Mélanomes par groupe :", [int(mel[te].sum()) for _, te in plis])

def jeu_pad(i, cible, train=False):
    return d.LesionDataset(images, i, cible[i], None, TAILLE_PAD, train)

cancer, melanome = ({n: np.zeros(len(pad)) for n in "AB"} for _ in range(2))
debut, fait, total = time.time(), 0, PLIS * GRAINES * 2
for pli, (tr, te) in enumerate(plis):
    for graine in range(GRAINES):
        for nom in "AB":
            cible = yp if nom == "A" else cp
            i_app = tr if nom == "A" else np.r_[tr, np.repeat(tr[mel[tr]], REPETE_MEL - 1)]
            torch.manual_seed(100 * graine + pli)
            m = d.DermNet(ARCH, pretrained=False, sorties=1 if nom == "A" else 3)
            m.backbone.load_state_dict(torch.load(f"backbone_{nom}.pt"))
            h = d.fit(m, lambda ep: d.loader(jeu_pad(i_app, cible, True), BS, shuffle=True),
                      None, None, EPOQUES_PAD, 1e-4, device, lr_neuf=3e-3)
            u, v = scores(nom, d.predict(m, d.loader(jeu_pad(te, cible), 128), device))
            cancer[nom][te] += u / GRAINES
            melanome[nom][te] += v / GRAINES
            fait += 1
            reste = (time.time() - debut) / fait * (total - fait) / 60
            print(f"{fait}/{total}  groupe {pli + 1}, essai {graine + 1}, réseau {nom}, perte finale {h[-1]['perte']:.3f}  (encore {reste:.0f} min environ)")
    pd.DataFrame({"img_id": pad.img_id, "patient": pad.patient, "diagnostic": pad.diagnostic, "groupe": np.select([np.isin(np.arange(len(pad)), t) for _, t in plis], range(1, PLIS + 1)),
                  **{f"cancer {n}": cancer[n] for n in "AB"}, **{f"melanome {n}": melanome[n] for n in "AB"}}).to_csv("predictions_melanome.csv", index=False)"""),
md("""## 4. Photo et réponses réunies

Une régression logistique réunit les scores de la photo et les réponses. Une case vide compte comme un « non », pour que le modèle ne puisse rien deviner à partir du silence.

Deux détecteurs travaillent ensemble : un pour tous les cancers, un pour le mélanome. **L'alerte part si l'un des deux la donne.** Chacun est réglé pour bien classer 95 % des lésions non malignes, ce qui donne environ 10 % de fausses alertes au total."""),
code("""tout, reponses = d.encode_questionnaire(pad), d.encode_questionnaire(pad, exclure=d.A_RISQUE)
reponses[:, [2, 6]] = tout[:, [2, 6]]                # « a grossi » et « a changé » : seulement « oui »

def croise(X, cible, spec=0.95):
    s, alerte = np.zeros(len(pad)), np.zeros(len(pad), dtype=bool)
    for tr, te in plis:
        m = LogisticRegression(max_iter=5000).fit(X[tr], cible[tr])
        limite = d.threshold_at_specificity(yp[tr], m.decision_function(X[tr]), spec)
        s[te] = m.decision_function(X[te])
        alerte[te] = s[te] > limite
    return s, alerte

def intervalle(f):
    bas, haut = d.bootstrap(yp, pad.patient, lambda i: f(i) if mel[i].any() else np.nan, BOOT)
    return f(np.arange(len(pad))), bas, haut

sortie, lignes = {}, []
for entree in ["Photo", "Photo + réponses"]:
    for nom in "AB":
        X = cancer[nom][:, None] if nom == "A" else np.stack([cancer[nom], melanome[nom]], 1)
        if entree != "Photo":
            X = np.hstack([X, reponses])
        s1, a1 = croise(X, yp)
        s2, a2 = croise(X, mel.astype(int))
        a = a1 | a2
        sortie[entree, nom] = s1, s2, a
        t = lambda f: "{:.3f} [{:.3f} ; {:.3f}]".format(*intervalle(f))
        lignes.append({"entrée": entree, "réseau": NOMS[nom],
                       "AUC cancer": t(lambda i: roc_auc_score(yp[i], s1[i])), "AUC mélanome": t(lambda i: auc_mel(cp[i], s2[i])),
                       "cancers repérés": f"{a[yp == 1].mean():.1%}", "fausses alertes": f"{a[yp == 0].mean():.1%}",
                       "mélanomes ratés": f"{(~a[mel]).sum()} sur {mel.sum()}"})
res = pd.DataFrame(lignes)
print(res.to_string(index=False))"""),
code("""# B moins A, sur les mêmes patients
for entree in ["Photo + réponses", "Photo"]:
    (a1, a2, a), (b1, b2, b) = sortie[entree, "A"], sortie[entree, "B"]
    print(entree)
    ecarts = {"AUC mélanome": lambda i: auc_mel(cp[i], b2[i]) - auc_mel(cp[i], a2[i]),
              "AUC cancer": lambda i: roc_auc_score(yp[i], b1[i]) - roc_auc_score(yp[i], a1[i]),
              "part des mélanomes repérés": lambda i: b[i][mel[i]].mean() - a[i][mel[i]].mean(),
              "part des cancers repérés": lambda i: b[i][yp[i] == 1].mean() - a[i][yp[i] == 1].mean(),
              "part de fausses alertes": lambda i: b[i][yp[i] == 0].mean() - a[i][yp[i] == 0].mean()}
    for nom, f in ecarts.items():
        v, bas, haut = intervalle(f)
        print(f"   {nom:28s} {v:+.3f} [{bas:+.3f} ; {haut:+.3f}]")
        if entree != "Photo" and nom == "AUC mélanome":
            verdict = "B est meilleur" if bas > 0 else "B est moins bon" if haut < 0 else "aucune différence établie"
print("\\nCRITÈRE FIXÉ À L'AVANCE :", verdict)"""),
code("""# Tous les réglages possibles : combien de mélanomes repérés pour combien de fausses alertes ?
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, entree in zip(axes, ["Photo", "Photo + réponses"]):
    for nom, couleur in [("A", "#8d93ad"), ("B", "#d9622b")]:
        s = sortie[entree, nom][1]
        limites = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
        ax.plot([(s[yp == 0] >= l).mean() for l in limites], [(s[mel] >= l).mean() for l in limites], color=couleur, lw=2, label=NOMS[nom])
    ax.set(title=entree, xlabel="Fausses alertes", xlim=(0, 1), ylim=(0, 1.01)); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Mélanomes repérés"); axes[1].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("melanome.png", dpi=200); plt.show()

res.to_csv("resultats_melanome.csv", index=False); res_isic.to_csv("resultats_melanome_isic.csv", index=False)
print("Fichiers à récupérer dans Output : predictions_melanome.csv, resultats_melanome.csv, resultats_melanome_isic.csv")"""),
md("""## À garder en tête

- PAD-UFES-20 ne compte que 52 photos de mélanome, venant de 36 patients. Une différence moyenne peut exister sans que ce test arrive à la voir.
- B change deux choses à la fois : les trois classes et la répétition des mélanomes. S'il est meilleur, on ne saura pas laquelle des deux a compté.
- Les photos d'ISIC 2024 viennent d'un scanner du corps entier, pas d'un smartphone.
- La régression reçoit des scores produits par validation croisée sur ces mêmes patients. A et B sont traités pareil, mais il faudra confirmer sur d'autres patients."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
for i, cell in enumerate(nb.cells):
    cell["id"] = f"m{i:02d}"
nbf.write(nb, here / "03_melanome.ipynb")
