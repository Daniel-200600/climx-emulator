# Émulateur climatique par analogues : compétition Kaggle ClimX

*[English version](README.md)*

Émulateur statistique du modèle climatique NorESM2-MM, développé pour la compétition Kaggle
[ClimX (main track)](https://www.kaggle.com/competitions/climx-main-track). Il prédit
15 indices de climat extrême, sur la grille native 192 × 288, pour le scénario SSP2-4.5
(2015-2100).

| | |
|---|---|
| **Score final** | 0,0983 (rNNSE régional), contre 0,048 pour ma première soumission |
| **Classement** | 210e sur 475 équipes |
| **Données** | ~130 Go de champs quotidiens (température, précipitations) |
| **Stack** | Python, NumPy, Numba, xarray, h5py, xclim, Hugging Face Hub, API Kaggle |
| **Licence** | MIT |

## Le problème

Un modèle de climat comme NorESM2-MM met des semaines de supercalculateur à simuler un
siècle. Le but de la compétition : construire un émulateur qui, à partir des seuls
forçages (CO2, aérosols…), reproduit le climat quotidien d'un scénario jamais vu.

Les règles imposent de produire d'abord des **champs quotidiens**, puis d'en calculer les
15 indices ETCCDI avec le code officiel :

* **chaleur** : jour le plus chaud (TXx), jours d'été (SU), nuits tropicales (TR), vagues
  de chaleur (WSDI) ;
* **froid** : nuit la plus froide (TNn), jours de gel (FD), jours sans dégel (ID), vagues
  de froid (CSDI) ;
* **saison de croissance** (GSL) ;
* **précipitations** : Rx5day, CDD, CWD, R95p, R10mm, SDII.

Aucune donnée externe n'est autorisée. La seule opération permise sur les indices est la
moyenne de plusieurs réalisations du même émulateur.

## La méthode

1. **Réchauffement global forcé.** Une régression ridge prédit le réchauffement moyen de
   la planète à partir du CO2 et des émissions globales de SO2, avec une mémoire
   exponentielle de 4 ans. Le modèle a été choisi par validation croisée « un scénario
   laissé de côté ».
2. **Années analogues.** Pour chaque année cible, je prends de vraies années simulées
   (historique et scénarios d'entraînement) au réchauffement proche et au niveau
   d'aérosols proche.
3. **Ajustement des champs quotidiens.** Chaque jour de l'année analogue est amené au
   niveau de réchauffement de l'année cible, cellule par cellule et mois par mois :
   décalage de la moyenne, mise à l'échelle des écarts de température, facteur
   multiplicatif sur la pluie.
4. **Ensemble.** Les 15 indices sont calculés sur 120 réalisations, puis moyennés.

## Les défis techniques

**Volume de données.** Les fichiers en pleine résolution pèsent ~130 Go, impossible à
traiter sur mon PC (4 cœurs, 12 Go de RAM). Tout tourne sur Kaggle : téléchargement de
chaque fichier, traitement, puis suppression pour libérer le disque, avec reprise
automatique quand Hugging Face limite le débit.

**Vitesse.** Le code officiel (xclim) aurait demandé des jours de calcul pour des milliers
d'années simulées. J'ai réécrit les 15 indices en Numba (compilé, parallèle) : les
résultats sont identiques au code officiel sur toutes les données d'entraînement, pour un
calcul environ 20 fois plus rapide.

**Débogage guidé par la métrique.** L'analyse du score indice par indice a révélé un bug
subtil : les données s'arrêtent le 30 décembre 2100, donc la dernière année ne compte que
364 jours. Avec 365 jours simulés, les indices qui valent « toute l'année » (saison de
croissance sous les tropiques, gel en Antarctique) étaient faussés. La correction a fait
passer la saison de croissance de 0,04 à 0,60, et le score global de validation de 0,124
à 0,173.

## Validation

Tous les réglages sont choisis sur les données d'entraînement, jamais sur le classement :
le scénario SSP3-7.0 est mis de côté et noté avec le code officiel des organisateurs.

| Version | Validation |
|---|---|
| Première version | 0,123 |
| Correction du calendrier (année 2100 de 364 jours) | 0,1725 |
| + mise à l'échelle des écarts de température | 0,1739 |
| + choix des analogues selon les aérosols (**soumise**) | **0,1747** |

Les indices de température sont bien prédits (vagues de chaleur 0,46, saison de croissance
0,60, nuits tropicales 0,39). Les indices de précipitations restent proches de zéro : leur
variabilité d'une année à l'autre relève surtout du hasard météorologique, imprévisible
par nature.

## Ce que j'en retiens

* Une validation fidèle à la métrique officielle vaut plus que n'importe quel réglage :
  c'est elle qui a mis au jour le bug du calendrier.
* Le détail par indice révèle ce qu'un score global masque.
* Sur des données massives, l'architecture du pipeline (téléchargement, mémoire, disque,
  reprises) compte autant que le modèle.

## Structure du dépôt

| Chemin | Contenu |
|---|---|
| `kernel/climx_analog.py` | pipeline complet, exécuté comme script Kaggle |
| `kaggle/*/kernel-metadata.json` | définitions des exécutions Kaggle |
| `make_push.sh` | prépare et lance une exécution sur Kaggle |
| `work/` | expériences en basse résolution : indices officiels, choix du modèle de réchauffement, vérification des indices |

Pour lancer le pipeline, voir la section *Running* du [README en anglais](README.md).
