"""Fabrique 02_comprendre.ipynb : le cours pratique."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md(r"""# Comprendre un réseau de neurones pour les images

On construit un petit réseau **en partant de zéro**, sur de vraies lésions d'ISIC 2024. Il est bien plus petit que le ResNet-50 du projet, mais les idées sont les mêmes.

**Plan**
1. Une image est un tableau de nombres
2. La convolution, calculée à la main
3. Le réseau complet
4. Comment il apprend
5. L'augmentation de données
6. L'entraînement
7. Ce que voit le réseau
8. Grad-CAM : où regarde-t-il ?
9. Le réseau prend-il un raccourci ?
10. Exercices

**Trois tâches à ne pas confondre**

| Tâche | Question | Réponse du modèle |
|---|---|---|
| Classification | Cette lésion est-elle suspecte ? | une probabilité |
| Détection d'objets | Où sont les lésions sur la photo ? | des rectangles |
| Segmentation | Quels pixels appartiennent à la lésion ? | un masque |

Ce cours traite la **classification**, le cœur du projet.

*Sur Kaggle : ajouter la compétition ISIC 2024. Le GPU n'est pas nécessaire.*"""),
code("""import io, os
from pathlib import Path
import h5py, numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn.functional as F
from torch import nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BLEU, ORANGE, GRIS = "#257de0", "#f47230", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "xtick.color": GRIS, "ytick.color": GRIS, "axes.labelcolor": GRIS,
                     "text.color": "#191919", "axes.titlesize": 11})
torch.manual_seed(0)

dossier = None
for d, sous, fichiers in os.walk(os.environ.get("DERM_ROOT", "/kaggle/input")):
    if "train-image.hdf5" in fichiers:
        dossier = Path(d)
    sous[:] = [s for s in sous if s != "train-image"]
assert dossier, "Ajoute la compétition ISIC 2024 avec Add Input."

# Tous les cas malins, et 3 fois plus de cas bénins tirés au sort.
meta = pd.read_csv(dossier / "train-metadata.csv", low_memory=False)
malins = meta[meta.target == 1]
df = pd.concat([malins, meta[meta.target == 0].sample(3 * len(malins), random_state=0)]).reset_index(drop=True)

TAILLE = 64
with h5py.File(dossier / "train-image.hdf5") as f:
    X = np.stack([np.asarray(Image.open(io.BytesIO(f[i][()])).convert("RGB").resize((TAILLE, TAILLE)))
                  for i in df.isic_id])
X = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255
Y = torch.tensor(df.target.to_numpy()).float()
print(len(df), "images dont", int(Y.sum()), "malignes")"""),
md(r"""## 1. Une image est un tableau de nombres

Une image en couleur a trois **canaux** : rouge, vert, bleu. Chaque pixel contient donc 3 nombres, ici entre 0 et 1.

En PyTorch, un groupe d'images a la forme (nombre d'images, canaux, hauteur, largeur)."""),
code("""print("Forme de toutes les images :", tuple(X.shape))
print("Pixel en haut à gauche de la 1re image (rouge, vert, bleu) :", X[0, :, 0, 0].numpy().round(2))

fig, axes = plt.subplots(2, 6, figsize=(10, 3.8))
for ligne, (classe, nom) in enumerate([(1, "Malin"), (0, "Bénin")]):
    for ax, i in zip(axes[ligne], np.flatnonzero(Y.numpy() == classe)[:6]):
        ax.imshow(X[i].permute(1, 2, 0)); ax.set_title(nom); ax.axis("off")
fig.tight_layout(); plt.show()"""),
md(r"""La différence n'est pas évidente à l'œil : c'est pour cela que le problème est difficile.

## 2. La convolution, calculée à la main

Une convolution fait glisser une petite grille de nombres, le **filtre**, sur l'image. À chaque position, elle multiplie case par case, puis additionne.

**Notations**
- $X$ : un morceau d'image de taille $3 \times 3$, et $X_{ij}$ son nombre à la ligne $i$, colonne $j$.
- $K$ : le filtre de taille $3 \times 3$, et $K_{ij}$ son nombre à la ligne $i$, colonne $j$.
- $c$ : le résultat de la convolution à cette position.

$$X = \begin{pmatrix}10&10&50\\10&10&50\\10&10&50\end{pmatrix} \qquad K = \begin{pmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{pmatrix}$$

**Calcul**

$c = \sum_{i=1}^{3}\sum_{j=1}^{3} X_{ij}K_{ij}$  (définition)

$c = 3 \times \big(10 \times (-1) + 10 \times 0 + 50 \times 1\big)$  (les trois lignes sont identiques)

$c = 3 \times 40$  (calcul de la parenthèse)

$c = 120$  (résultat)

Ce filtre donne un grand nombre quand la droite est plus claire que la gauche : il **détecte les bords verticaux**. Sur une zone uniforme, il donne 0."""),
code("""x = torch.tensor([[10., 10, 50]] * 3)
k = torch.tensor([[-1., 0, 1]] * 3)
print("À la main  :", (x * k).sum().item())
print("Par PyTorch :", F.conv2d(x[None, None], k[None, None]).item())
print("Zone uniforme :", F.conv2d(torch.full((1, 1, 3, 3), 10.), k[None, None]).item())

# Le même filtre et sa version horizontale, sur une vraie lésion
gris = X[2].mean(0)[None, None]
bords = [F.conv2d(gris, f[None, None])[0, 0].abs() for f in (k, k.T)]
fig, axes = plt.subplots(1, 3, figsize=(8, 3))
for ax, im, t in zip(axes, [X[2].permute(1, 2, 0), *bords], ["Image", "Bords verticaux", "Bords horizontaux"]):
    ax.imshow(im, cmap="gray"); ax.set_title(t); ax.axis("off")
fig.tight_layout(); plt.show()"""),
md(r"""**L'idée clé du deep learning :** on n'écrit pas les filtres nous-mêmes. Le réseau **apprend** les nombres de $K$ qui l'aident à répondre.

## 3. Le réseau complet

Un bloc enchaîne quatre opérations :

| Opération | Rôle |
|---|---|
| **Convolution** | cherche des motifs (bords, taches, textures) |
| **Normalisation** (*BatchNorm*) | garde des nombres d'une taille raisonnable, ce qui stabilise l'apprentissage |
| **ReLU** | remplace les nombres négatifs par 0. Sans elle, empiler des couches reviendrait à n'en avoir qu'une |
| **Max-pooling** | garde le plus grand nombre de chaque carré $2 \times 2$, donc divise la hauteur et la largeur par 2 |

Les premiers blocs voient des détails simples. Les derniers combinent ces détails en formes plus complexes."""),
code("""def bloc(entree, sortie, pooling=True):
    couches = [nn.Conv2d(entree, sortie, 3, padding=1), nn.BatchNorm2d(sortie), nn.ReLU()]
    return nn.Sequential(*couches, *([nn.MaxPool2d(2)] if pooling else []))

class PetitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocs = nn.Sequential(bloc(3, 16), bloc(16, 32), bloc(32, 64), bloc(64, 128, pooling=False))
        self.dropout = nn.Dropout(0.3)      # éteint 30 % des nombres au hasard pendant l'entraînement
        self.sortie = nn.Linear(128, 1)     # 128 nombres -> 1 score

    def forward(self, x):
        cartes = self.blocs(x)              # 128 cartes de 8 x 8
        resume = cartes.mean(dim=(2, 3))    # moyenne de chaque carte : 128 nombres
        return self.sortie(self.dropout(resume)).squeeze(1)

cnn = PetitCNN()
t = X[:1]
print("Entrée       ", tuple(t.shape))
for n, b in enumerate(cnn.blocs, 1):
    t = b(t); print(f"Après bloc {n} ", tuple(t.shape))
print("Nombres à apprendre :", sum(p.numel() for p in cnn.parameters()))"""),
md(r"""## 4. Comment il apprend

Prenons le plus petit réseau possible : **un seul neurone**, avec une seule entrée.

**Notations**
- $x = 2$ : l'entrée.
- $w = 0{,}5$ : le poids, c'est-à-dire le nombre à apprendre.
- $s$ : le score calculé par le neurone.
- $p$ : la probabilité annoncée que la lésion soit maligne.
- $y = 1$ : la vraie réponse (1 = malin, 0 = bénin).
- $L$ : la **perte**, qui mesure l'erreur. Elle est grande si le modèle se trompe avec assurance.
- $\eta = 0{,}1$ : le pas d'apprentissage.

**Étape 1 : prédire**

$s = w\,x = 0{,}5 \times 2 = 1$  (calcul du neurone)

$p = \dfrac{1}{1+e^{-s}} \approx 0{,}731$  (la sigmoïde transforme un score en probabilité)

**Étape 2 : mesurer l'erreur**

$L = -\,y\ln(p) - (1-y)\ln(1-p)$  (définition de l'entropie croisée)

$L = -\ln(0{,}731) \approx 0{,}313$  (car $y = 1$)

**Étape 3 : trouver dans quel sens corriger $w$**

$\dfrac{\partial L}{\partial s} = p - y \approx -0{,}269$  (dérivée de l'entropie croisée avec la sigmoïde)

$\dfrac{\partial s}{\partial w} = x = 2$  (car $s = w\,x$)

$\dfrac{\partial L}{\partial w} = \dfrac{\partial L}{\partial s}\cdot\dfrac{\partial s}{\partial w} \approx -0{,}538$  (dérivée d'une composée)

**Étape 4 : corriger**

$w_{\text{nouveau}} = w - \eta\,\dfrac{\partial L}{\partial w}$  (descente de gradient)

$w_{\text{nouveau}} \approx 0{,}5 + 0{,}1 \times 0{,}538 \approx 0{,}554$  (résultat)

Avec ce nouveau poids, la perte passe de 0,313 à environ 0,285 : le neurone s'est amélioré. La **rétropropagation** fait ce calcul pour tous les poids du réseau, couche par couche, en partant de la fin."""),
code("""w = torch.tensor(0.5, requires_grad=True)
perte = F.binary_cross_entropy_with_logits(w * 2, torch.tensor(1.))
perte.backward()                       # PyTorch calcule la dérivée tout seul
nouveau = w - 0.1 * w.grad
print(f"perte {perte.item():.3f} | dérivée {w.grad.item():.3f} | nouveau poids {nouveau.item():.3f}")
print(f"nouvelle perte {F.binary_cross_entropy_with_logits(nouveau * 2, torch.tensor(1.)).item():.3f}")"""),
md("""## 5. L'augmentation de données

Une lésion retournée ou un peu plus sombre reste la même lésion. On modifie donc les images au hasard pendant l'entraînement : le réseau ne peut pas les apprendre par cœur et devient plus robuste.

**Attention :** une modification ne doit pas changer la réponse. Transformer fortement les couleurs serait risqué, car la couleur est un signe médical."""),
code("""def augmente(x):
    if torch.rand(1) < 0.5: x = x.flip(3)                         # miroir horizontal
    if torch.rand(1) < 0.5: x = x.flip(2)                         # miroir vertical
    x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))       # quart de tour
    lumiere = 1 + 0.3 * (torch.rand(len(x), 1, 1, 1) - 0.5)       # luminosité : +/- 15 %
    return (x * lumiere).clamp(0, 1)

fig, axes = plt.subplots(1, 6, figsize=(10, 2))
for n, ax in enumerate(axes):
    ax.imshow((X[2:3] if n == 0 else augmente(X[2:3]))[0].permute(1, 2, 0))
    ax.set_title("Originale" if n == 0 else f"Version {n}"); ax.axis("off")
fig.tight_layout(); plt.show()"""),
md("""## 6. L'entraînement

On sépare les patients en trois groupes :
- **entraînement** : le réseau apprend dessus ;
- **validation** : on choisit la meilleure époque dessus ;
- **test** : utilisé une seule fois, à la fin.

Une même personne n'est jamais dans deux groupes. Sinon, le réseau pourrait reconnaître sa peau au lieu de reconnaître la maladie.

Une **époque** est un passage sur toutes les images d'entraînement. L'**AUC** est la probabilité que le réseau donne un score plus élevé à une lésion maligne qu'à une bénigne : 0,5 correspond au hasard et 1 est parfait."""),
code("""plis = [te for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(df, df.target, df.patient_id)]
i_test, i_val, i_train = plis[0], plis[1], np.concatenate(plis[2:])
assert not set(df.patient_id[i_train]) & set(df.patient_id[np.r_[i_val, i_test]])

@torch.no_grad()
def scores(i):
    cnn.eval()
    return torch.cat([cnn(X[j]) for j in torch.as_tensor(i).split(256)]).numpy()

def auc(i):
    return roc_auc_score(Y[i], scores(i))

opt = torch.optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-2)
poids_malin = torch.tensor(3.)              # 3 fois plus de bénins : une erreur sur un malin compte triple
histoire, meilleur = [], (0, None)
for epoque in range(20):
    cnn.train()
    for j in torch.as_tensor(i_train)[torch.randperm(len(i_train))].split(32):
        score = cnn(augmente(X[j]))                                                        # 1. prédire
        perte = F.binary_cross_entropy_with_logits(score, Y[j], pos_weight=poids_malin)    # 2. mesurer l'erreur
        opt.zero_grad(); perte.backward()                                                  # 3. calculer les dérivées
        opt.step()                                                                         # 4. corriger les poids
    histoire.append((auc(i_train), auc(i_val)))
    if histoire[-1][1] > meilleur[0]:
        meilleur = histoire[-1][1], {k: v.clone() for k, v in cnn.state_dict().items()}
cnn.load_state_dict(meilleur[1])
print(f"AUC sur le test, jamais utilisé avant : {auc(i_test):.3f} ({int(Y[i_test].sum())} cas malins)")"""),
code("""h = np.array(histoire); ep = np.arange(1, len(h) + 1)
fig, ax = plt.subplots(figsize=(7, 3.8))
for col, nom, c in [(0, "Entraînement", BLEU), (1, "Validation", ORANGE)]:
    ax.plot(ep, h[:, col], color=c, lw=2, label=nom)
ax.set(xlabel="Époque", ylabel="AUC", xticks=ep[::2]); ax.set_title("AUC à chaque époque", loc="left")
ax.grid(axis="y", color="#e7e7e7", lw=0.8); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); plt.show()"""),
md("""**Comment lire ce graphique :** si la courbe d'entraînement monte alors que celle de validation stagne ou baisse, le réseau apprend par cœur. C'est le **surapprentissage**. On garde donc l'époque où la validation est la meilleure.

Ce score vient d'un petit réseau et d'un échantillon avec 25 % de cas malins. Il sert à apprendre, **ce n'est pas le résultat du projet**.

## 7. Ce que voit le réseau

Chaque filtre produit une **carte** : claire là où son motif est présent. Voici 6 cartes du premier bloc et 6 du dernier."""),
code("""cnn.eval()
candidats = i_test[Y[i_test].numpy() == 1]
exemple = X[candidats[np.argsort(-scores(candidats))[:1]]]    # la lésion maligne du test la mieux repérée
with torch.no_grad():
    premier = cnn.blocs[0](exemple)[0]
    dernier = cnn.blocs(exemple)[0]
fig, axes = plt.subplots(2, 7, figsize=(11, 3.6))
for ligne, (cartes, nom) in enumerate([(premier, "Bloc 1"), (dernier, "Bloc 4")]):
    axes[ligne, 0].imshow(exemple[0].permute(1, 2, 0)); axes[ligne, 0].set_title("Image")
    for ax, n in zip(axes[ligne, 1:], cartes.mean((1, 2)).argsort(descending=True)[:6]):
        ax.imshow(cartes[n], cmap="gray"); ax.set_title(f"{nom}, carte {int(n)}", fontsize=9)
for ax in axes.flat: ax.axis("off")
fig.tight_layout(); plt.show()"""),
md(r"""Les cartes du bloc 1 ressemblent encore à l'image. Celles du bloc 4 sont petites et abstraites. Leur contour sombre n'a rien de médical : il vient des zéros que la convolution ajoute autour de l'image (`padding`).

## 8. Grad-CAM : où regarde le réseau ?

**Notations**
- $s$ : le score donné par le réseau à l'image.
- $A^k$ : la carte numéro $k$ du dernier bloc, et $A^k_{ij}$ son nombre à la ligne $i$, colonne $j$.
- $N = 64$ : le nombre de cases d'une carte ($8 \times 8$).
- $\alpha_k$ : l'importance de la carte $k$ pour le score.
- $G$ : l'image de chaleur finale, et $G_{ij}$ sa valeur à la ligne $i$, colonne $j$.

**Calcul**

$\alpha_k = \dfrac{1}{N}\sum_{i,j}\dfrac{\partial s}{\partial A^k_{ij}}$  (si on augmente la carte $k$, de combien monte le score ?)

$G_{ij} = \mathrm{ReLU}\Big(\sum_k \alpha_k A^k_{ij}\Big)$  (somme des cartes selon leur importance ; ReLU ne garde que ce qui pousse vers « malin »)"""),
code("""def grad_cam(image):
    cnn.eval()
    A = cnn.blocs(image).detach().requires_grad_(True)     # les cartes du dernier bloc
    s = cnn.sortie(A.mean(dim=(2, 3))).sum()               # le score
    s.backward()                                           # dérivées de s par rapport à A
    alpha = A.grad.mean(dim=(2, 3), keepdim=True)          # importance de chaque carte
    G = F.relu((alpha * A.detach()).sum(1, keepdim=True))
    G = F.interpolate(G, size=TAILLE, mode="bilinear")[0, 0]   # agrandie à la taille de l'image
    return G / (G.max() + 1e-8), s.item()

z = scores(candidats); ordre = np.argsort(-z)
choix = candidats[np.r_[ordre[:3], ordre[-3:]]]            # 3 cas malins bien repérés, 3 mal repérés
fig, axes = plt.subplots(2, 6, figsize=(11, 4))
for n, i in enumerate(choix):
    G, s = grad_cam(X[i:i + 1])
    axes[0, n].imshow(X[i].permute(1, 2, 0)); axes[0, n].set_title(f"{'Repéré' if n < 3 else 'Mal repéré'}\\nscore {s:.1f}", fontsize=9)
    axes[1, n].imshow(X[i].mean(0), cmap="gray"); axes[1, n].imshow(G, cmap="Oranges", alpha=0.6 * G.numpy(), vmin=0, vmax=1)
for ax in axes.flat: ax.axis("off")
fig.tight_layout(); plt.show()"""),
md("""**Comment lire :** plus l'orange est fort, plus la zone a poussé le score vers « malin ». Si l'orange est sur la lésion, c'est rassurant. S'il est sur un poil, un bord ou une marque, le réseau utilise peut-être un mauvais indice.

**Limite :** Grad-CAM montre *où* le réseau regarde, pas *pourquoi*. Une carte bien placée ne prouve pas que la réponse est bonne.

## 9. Le réseau prend-il un raccourci ?

Certaines images bien notées sont surtout très rouges. Pour tester ce soupçon, on résume chaque image par **3 nombres seulement**, sa couleur moyenne, sans aucune forme. On entraîne ensuite un modèle très simple dessus, avec les mêmes patients."""),
code("""from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
couleur = X.mean((2, 3)).numpy()
simple = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(couleur[i_train], Y[i_train])
auc_couleur, auc_cnn = roc_auc_score(Y[i_test], simple.decision_function(couleur[i_test])), auc(i_test)

# Écart et intervalle à 95 %, en retirant au sort les patients du test
rng = np.random.default_rng(0)
yt, z1, z2 = Y[i_test].numpy(), scores(i_test), simple.decision_function(couleur[i_test])
groupes = list(pd.Series(range(len(i_test))).groupby(df.patient_id.to_numpy()[i_test]).indices.values())
ecarts = []
for _ in range(1000):
    j = np.concatenate([groupes[g] for g in rng.integers(len(groupes), size=len(groupes))])
    ecarts.append(roc_auc_score(yt[j], z1[j]) - roc_auc_score(yt[j], z2[j]))
bas, haut = np.percentile(ecarts, [2.5, 97.5])
print(f"AUC avec la couleur moyenne seule : {auc_couleur:.3f}")
print(f"AUC du petit réseau               : {auc_cnn:.3f}")
print(f"Écart : {auc_cnn - auc_couleur:+.3f}, intervalle à 95 % [{bas:+.3f} ; {haut:+.3f}]")"""),
md("""**Comment lire :** plus le score de la couleur seule est proche de celui du réseau, moins on peut affirmer que le réseau a appris la forme des lésions. Si l'intervalle de l'écart contient 0, la différence n'est pas établie.

**Pourquoi c'est important ici :** un modèle qui s'appuie sur la rougeur peut mal marcher sur une peau foncée, où la rougeur se voit moins. C'est une raison concrète de tester l'équité entre couleurs de peau.

## 10. Exercices

Change une seule chose à la fois, relance depuis la section 3 et compare la **validation**, pas le test.

1. Remplace `augmente(X[j])` par `X[j]`. L'écart entre entraînement et validation change-t-il ?
2. Mets `poids_malin` à 1. Que deviennent les scores des lésions malignes ?
3. Enlève le quatrième bloc (la dernière couche reçoit alors 64 nombres). Est-ce moins bon ?

**Questions à savoir expliquer en entretien**
- Pourquoi sépare-t-on par patient et non par image ?
- À quoi sert ReLU ?
- Pourquoi garde-t-on un test utilisé une seule fois ?
- Que montre Grad-CAM, et que ne montre-t-il pas ?"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02d}"
nbf.write(nb, Path(__file__).parent / "02_comprendre.ipynb")
