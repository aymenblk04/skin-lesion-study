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
- [ ] Améliorer la détection des mélanomes
- [ ] Comparaison avec un Vision Transformer pré-entraîné (DINOv2)
- [ ] Performance par couleur de peau, sur DDI
- [ ] Modèle branché dans l'appli

## Méthode

1. Pré-entraînement sur ISIC 2024 : 401 059 images, dont 393 malignes.
2. Adaptation à PAD-UFES-20 : 2 298 photos de smartphone, 1 373 patients.
3. Validation croisée en 5 parties, sans jamais mélanger les patients.
4. Comparaison de trois modèles : questionnaire seul, image seule, image + questionnaire.
5. Intervalles de confiance à 95 %, obtenus en retirant au sort les patients.

## Premiers résultats

ResNet-50 sur les 2 298 photos de PAD-UFES-20, en validation croisée par patient.

| Modèle | AUC | Écart avec la photo |
|---|---|---|
| Photo seule | 0,865 [0,847 ; 0,882] | |
| Réponses sûres | 0,843 [0,824 ; 0,863] | −0,022 [−0,045 ; +0,002] |
| **Photo + réponses sûres** | **0,910 [0,897 ; 0,924]** | **+0,045 [+0,034 ; +0,057]** |
| Photo + toutes les réponses | 0,939 [0,928 ; 0,950] | +0,074 [+0,061 ; +0,089] |

Sur ces données, le questionnaire améliore donc la détection. Le score de la photo et les réponses sont réunis par une régression logistique.

Cancers ratés, avec une limite réglée pour environ 10 % de fausses alertes :

| Cancer | Photo seule | Photo + réponses sûres |
|---|---|---|
| Mélanome | 42 sur 52 | 46 sur 52 |
| Carcinome épidermoïde | 87 sur 192 | 66 sur 192 |
| Carcinome basocellulaire | 319 sur 845 | 151 sur 845 |
| **Cancers repérés** | **58,9 %** | **75,8 %**, soit +17,0 points [+13,6 ; +20,3] |

À lire avec prudence :

- **Réponses manquantes.** « A grossi » et « a changé » sont vides pour 32 % des cas malins, contre 4 % des autres. Savoir seulement si ces cases sont remplies donne déjà une AUC de 0,633. Les « réponses sûres » excluent ces deux questions ; la dernière ligne les contient.
- **Choix fait après coup.** Cette combinaison a été testée après l'échec d'un premier réseau unique (AUC 0,871), dont la partie questionnaire apprenait trop lentement. À confirmer sur d'autres patients.
- **Mélanomes.** Le modèle en rate 46 sur 52. Il ne doit pas être présenté comme un détecteur de mélanome.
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
| `derm.py` | données, modèle, entraînement, évaluation |
| `build_notebook.py`, `build_lesson.py` | fabriquent les deux notebooks |
| `tests/` | tests de `derm.py` |
| `appli/`, `etude/` | maquette de l'appli et page d'étude |
| `analyse/` | analyse interactive du petit réseau et graphiques |
| `experiences/` | entraînements répétés du petit réseau, et leurs résultats |

## Lancer

Sur Kaggle : importer `01_baseline.ipynb`, activer un GPU et Internet, puis ajouter la compétition ISIC 2024 et un jeu contenant PAD-UFES-20.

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
