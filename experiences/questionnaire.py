"""Photo et questionnaire sur PAD-UFES-20, à partir des prédictions de 01_baseline.ipynb.

Usage : python experiences/questionnaire.py metadata.csv predictions_pad.csv [scores.csv]

Les réponses vides trahissent le diagnostic. Trois façons de traiter « a grossi » et « a changé » :
- sans : on retire les deux questions ;
- oui  : on ne garde que « oui ». Une case vide compte comme « non », le modèle ne peut pas la voir ;
- tout : oui, non et vide sont distincts. Le modèle peut profiter du silence.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import derm as d

x = pd.read_csv(sys.argv[2]).merge(pd.read_csv(sys.argv[1]), on="img_id", how="left", validate="1:1")
y = x.y.to_numpy()
assert (y == x.diagnostic.isin(d.MALIGNANT)).all()
mel, benin = (x.diagnostic == "MEL").to_numpy(), y == 0
p = np.clip(x["proba Image seule"].to_numpy(), 1e-6, 1 - 1e-6)
photo = np.log(p / (1 - p))[:, None]
tout, sans = d.encode_questionnaire(x), d.encode_questionnaire(x, exclure=d.A_RISQUE)
oui = sans.copy()
oui[:, [2, 6]] = tout[:, [2, 6]]
PLIS = d.split_by_patient(x, 5)


def croise(X, cible=y, garde=np.ones(len(x), bool), spec=0.90):
    """Score et alerte pour chaque image, par un modèle qui n'a pas vu ce patient.
    La limite vise une part `spec` de lésions non malignes bien classées, sur les patients d'entraînement."""
    s, a = np.full(len(x), np.nan), np.zeros(len(x), bool)
    for tr, te in PLIS:
        tr, te = tr[garde[tr]], te[garde[te]]
        m = LogisticRegression(max_iter=5000).fit(X[tr], cible[tr])
        limite = d.threshold_at_specificity(y[tr], m.predict_proba(X[tr])[:, 1], spec)
        s[te] = m.predict_proba(X[te])[:, 1]
        a[te] = s[te] > limite
    return s, a


def ic(f, garde=np.ones(len(x), bool)):
    k = np.flatnonzero(garde)
    lo, hi = d.bootstrap(y[k], x.patient.to_numpy()[k], lambda i: f(k[i]))
    return f"{f(k):.3f} [{lo:.3f} ; {hi:.3f}]"


def ligne(nom, s, a, garde=np.ones(len(x), bool)):
    def auc_mel(i):
        i = i[mel[i] | benin[i]]
        return roc_auc_score(mel[i], s[i])
    rates = "  ".join(f"{t} {(~a[k]).sum()}/{k.sum()}" for t in ("MEL", "SCC", "BCC")
                      for k in [(x.diagnostic == t).to_numpy() & garde])
    print(f"{nom:34s} AUC {ic(lambda i: roc_auc_score(y[i], s[i]), garde)}  mélanome {ic(auc_mel, garde)}  "
          f"repérés {a[garde & (y == 1)].mean():.3f}  fausses alertes {a[garde & benin].mean():.3f}  ratés : {rates}")


if __name__ == "__main__":
    R = {"Photo": croise(photo), "Photo + sans": croise(np.hstack([photo, sans])),
         "Photo + oui": croise(np.hstack([photo, oui])), "Photo + tout": croise(np.hstack([photo, tout]))}
    for n, (s, a) in R.items():
        ligne(n, s, a)
    print("Gain de « oui » sur la photo :", ic(lambda i: roc_auc_score(y[i], R["Photo + oui"][0][i]) - roc_auc_score(y[i], R["Photo"][0][i])))
    print("Cancers en plus :", ic(lambda i: R["Photo + oui"][1][i][y[i] == 1].mean() - R["Photo"][1][i][y[i] == 1].mean()))

    plein = (tout[:, 2] + tout[:, 3] > 0) & (tout[:, 6] + tout[:, 7] > 0)
    print(f"\nSeulement les {plein.sum()} images où les deux questions ont une réponse")
    for n, X in {"Photo": photo, "Photo + sans": np.hstack([photo, sans]), "Photo + oui": np.hstack([photo, oui])}.items():
        ligne(n, *croise(X, garde=plein), garde=plein)

    print("\nUn second modèle ne cherche que le mélanome. Alerte si l'un des deux la donne.")
    X = np.hstack([photo, oui])
    ligne("Spécialiste mélanome", *croise(X, cible=mel.astype(int)))
    detecte = lambda a: ic(lambda i: a[i][mel[i]].mean() if mel[i].any() else np.nan)
    def bilan(nom, a):
        print(f"{nom:44s} fausses alertes {a[benin].mean():.3f}  cancers repérés {a[y == 1].mean():.3f}  "
              f"mélanomes ratés {(~a[mel]).sum()}/{mel.sum()}, repérés {detecte(a)}")
    # À nombre égal de fausses alertes, le spécialiste fait-il mieux qu'un seul modèle plus prudent ?
    for spec in (0.95, 0.90):
        deux = croise(X, spec=spec)[1] | croise(X, cible=mel.astype(int), spec=spec)[1]
        bilan(f"Deux modèles, chacun réglé à {spec:.0%}", deux)
        essais = [(abs(a[benin].mean() - deux[benin].mean()), q, a) for q in np.arange(.70, .96, .01) for a in [croise(X, spec=q)[1]]]
        _, q, un = min(essais, key=lambda t: t[0])
        bilan(f"  Un seul modèle, réglé à {q:.0%}", un)
        print("   mélanomes repérés en plus :", ic(lambda i: deux[i][mel[i]].mean() - un[i][mel[i]].mean() if mel[i].any() else 0.0))

    if len(sys.argv) > 3:      # scores de chaque photo, sans identifiant, pour les graphiques
        pd.DataFrame({"photo": R["Photo"][0], "reponses": croise(oui)[0], "groupe": np.where(mel, "melanome", np.where(y == 1, "autre cancer", "non malin"))}
                     ).round(4).sample(frac=1, random_state=0).to_csv(sys.argv[3], index=False)
