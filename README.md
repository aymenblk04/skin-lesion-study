# Lésions de la peau : une photo suffit-elle ?

Étude de deep learning sur la détection de lésions suspectes à partir d'une photo de smartphone et de huit questions.

**Question :** le questionnaire améliore-t-il vraiment la détection, par rapport à la photo seule ?

> Projet de recherche. Ce n'est pas un outil de diagnostic et il ne remplace pas un médecin.

![Page d'étude](apercus/etude.png)

## État du projet

- [x] Données séparées par patient, modèle ResNet-50 et évaluation (`01_baseline.ipynb`)
- [x] Cours pratique : convolution, apprentissage, Grad-CAM (`02_comprendre.ipynb`)
- [x] Maquette de l'appli et page d'étude
- [x] Analyse interactive : le petit réseau tourne dans le navigateur (`analyse/`)
- [x] Premiers résultats de ResNet-50 sur PAD-UFES-20
- [x] Apport du questionnaire, sans les deux questions à risque
- [ ] Un seul réseau pour la photo et le questionnaire, avec le réglage corrigé : **à relancer**
- [x] Cancers ratés par type
- [x] Second modèle pour le mélanome
- [ ] Réseau qui distingue le mélanome des autres cancers (`03_melanome.ipynb`) : **à lancer sur Kaggle**
- [ ] Confirmer sur d'autres patients
- [ ] Comparaison avec un Vision Transformer pré-entraîné (DINOv2)
- [ ] Performance par couleur de peau, sur DDI
- [x] Analyse animée dans l'appli, avec les vrais calculs du petit réseau
- [ ] Modèle branché dans l'appli

## Méthode

1. Pré-entraînement sur ISIC 2024 : 401 059 images, dont 393 malignes.
2. Adaptation à PAD-UFES-20 : 2 298 photos de smartphone, 1 373 patients.
3. Validation croisée en 5 parties, sans jamais mélanger les patients.
4. Comparaison de trois modèles : questionnaire seul, image seule, image + questionnaire.
5. Intervalles de confiance à 95 %, obtenus en retirant au sort les patients.

## Premiers résultats

Sur le test d'ISIC 2024, ResNet-50 atteint une AUC de 0,911 [0,859 ; 0,949].

Sur les 2 298 photos de PAD-UFES-20, en validation croisée par patient, le score de la photo et les réponses sont réunis par une régression logistique (`experiences/questionnaire.py`) :

| Modèle | AUC | Cancers repérés | Fausses alertes | Mélanomes ratés |
|---|---|---|---|---|
| Photo | 0,869 [0,850 ; 0,885] | 58,9 % | 9,8 % | 44 sur 52 |
| Photo + réponses, sans « a grossi » ni « a changé » | 0,911 [0,897 ; 0,924] | 76,0 % | 11,2 % | 45 sur 52 |
| **Photo + réponses, case vide = « non »** | **0,916 [0,902 ; 0,928]** | **78,3 %** | **10,3 %** | **30 sur 52** |
| Photo + réponses, cases vides visibles | 0,941 [0,929 ; 0,952] | 85,3 % | 10,3 % | 24 sur 52 |

Le questionnaire améliore donc la détection sur ces données : +0,047 d'AUC [+0,036 ; +0,061].

**Le mélanome demande son propre modèle.** Ici, aucun mélanome ne saigne ni ne fait mal, à l'inverse de nombreux carcinomes. Un second modèle qui ne cherche que le mélanome, avec une alerte si l'un des deux la donne :

| Fausses alertes | Un seul modèle | Deux modèles | Mélanomes repérés en plus |
|---|---|---|---|
| environ 10 % | 30 ratés sur 52 | 19 ratés sur 52 | +21 points [+7 ; +39] |
| environ 19 % | 25 ratés sur 52 | 13 ratés sur 52 | +23 points [+11 ; +37] |

En échange, à 10 % de fausses alertes, l'ensemble des cancers est moins bien repéré : 68,6 % au lieu de 78,3 %.

À lire avec prudence :

- **Réponses manquantes.** « A grossi » et « a changé » sont vides pour 32 % des cas malins, contre 4 % des autres. Le modèle qui voit les cases vides peut deviner le diagnostic : son score n'est pas retenu.
- **Choix faits après coup.** Plusieurs variantes ont été comparées sur les mêmes patients. À confirmer sur d'autres.
- **Peu de mélanomes.** 52 photos, 36 patients.
- **Peaux foncées.** 11 images seulement parmi celles dont la couleur de peau est connue : aucune conclusion possible.

## L'analyse interactive

![Le réseau en trois dimensions](apercus/analyse.png)

Ouvrir `analyse/index.html` : on change la lumière, la netteté ou la couleur d'une photo, on cache une zone, et le petit réseau recalcule son score. Les mesures répétées viennent de `experiences/petit_reseau.py` : 48 entraînements, 6 découpages des patients par réglage.

## Premier essai

Un petit réseau de 98 049 paramètres, entraîné de zéro sur 943 images d'ISIC 2024, est testé sur 314 images de patients jamais vus. L'échantillon est enrichi en cas malins : ce n'est pas le résultat final du projet.

| Modèle | AUC |
|---|---|
| Couleur moyenne seule | 0,739 |
| Petit réseau convolutif | 0,877 |

Écart : +0,138, intervalle à 95 % [+0,074 ; +0,205].

## L'appli

![Trois écrans de l'appli](apercus/appli.png)

Maquette cliquable : ouvrir `appli/index.html`. Aucun modèle n'est encore branché, le résultat affiché est fictif.

## Fichiers

| Fichier | Contenu |
|---|---|
| `01_baseline.ipynb` | notebook Kaggle complet |
| `02_comprendre.ipynb` | cours pratique, avec ses sorties |
| `03_melanome.ipynb` | notebook Kaggle : apprendre au réseau à distinguer le mélanome |
| `derm.py` | données, modèle, entraînement, évaluation |
| `build_notebook.py`, `build_lesson.py`, `build_melanome.py` | fabriquent les notebooks |
| `tests/` | tests de `derm.py` |
| `appli/`, `etude/` | maquette de l'appli et page d'étude |
| `analyse/` | analyse interactive du petit réseau et graphiques |
| `experiences/` | entraînements répétés du petit réseau, et analyse du questionnaire |

## Lancer

Sur Kaggle : importer `01_baseline.ipynb` ou `03_melanome.ipynb`, activer un GPU et Internet, puis ajouter la compétition ISIC 2024 et un jeu contenant PAD-UFES-20.

En local, pour les tests :

```bash
pip install -r requirements.txt
```

```bash
PYTHONPATH=. pytest tests
```

## Limites

- Peu de photos de smartphone, donc une incertitude importante.
- Dans PAD-UFES-20, toutes les lésions cancéreuses sont biopsiées, mais pas toutes les autres : les réponses peuvent refléter ce tri médical.
- DDI ne compte que 48 lésions malignes sur peau foncée : de petits écarts ne pourront pas être établis.

## Données et crédits

Aucun jeu de données n'est inclus. `analyse/` contient huit images d'ISIC 2024 sous licence CC-0 ou CC-BY, réduites à 64 × 64 pixels, avec leurs auteurs en bas de page. `02_comprendre.ipynb` affiche quelques images d'ISIC 2024, réduites, et parfois retournées ou assombries.

- **ISIC 2024 (SLICE-3D)** : International Skin Imaging Collaboration, <https://doi.org/10.34970/2024-slice-3d>, licence [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Images : Hospital Clínic de Barcelona, Memorial Sloan Kettering Cancer Center, Hospital of Basel, FNQH Cairns, The University of Queensland, Melanoma Institute Australia, Monash University and Alfred Health, University of Athens Medical School, Medical University of Vienna.
- **PAD-UFES-20** : Pacheco et al., Data in Brief, 2020, [article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321) et [données](https://data.mendeley.com/datasets/zr7vgbcyr2/1).
- **DDI** : Daneshjou et al., Science Advances, 2022, [article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9374341).
