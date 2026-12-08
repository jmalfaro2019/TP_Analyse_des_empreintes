# Journal TP2 — Guider la reconnaissance d'actions par la biomécanique

Journal des décisions et des expériences. Une ligne par exécution, avec ce qui a changé et ce que
ça a donné. Les chiffres se remplissent après chaque passage sur le serveur.

## Protocole (figé avant les résultats)

| Choix | Valeur | Pourquoi |
| --- | --- | --- |
| Encodeur | CNN 1D du TP1 + global average pooling → `z` de 256 | `z = encoder(ips)` du sujet 2 ; implémentation unique : 222 915 paramètres pour 30 classes |
| Fenêtre | 200 points de temps relatif 0→1 | même format que le TP1 |
| Classes | 30 (T-pose exclue) | TP2 reconnaît 30 actions ; la T-pose encadre chaque séquence |
| Validation | LOSO strict, 3 sujets de train en validation interne, early stopping | règle du professeur (sujet jamais vu) |
| Standardisation | moyenne/écart-type des seuls sujets d'entraînement | pas de fuite |
| Folds de développement | `S02, S06, S18, S30` | fixés avant de voir les résultats ; bilan sur les 32 |
| Seuil de contact | force > 2 % du poids de corps | à revalider visuellement (base, §4) |
| Unités | force en N → /mg **une fois** ; COP déjà dans [-0.5, +0.5] → pas de deuxième division | README HUMAPS-4D |
| Pseudo-cibles | pic, moyenne, uni-, bi-, non-appui | calculées sur les signaux, pas annotées |
| Plancher d'écart-type (M6) | 0,25 (échelles standardisées) | stabilité des classes peu variables |

## Résultats (à remplir)

### Développement (4 folds : S02, S06, S18, S30)

| Modèle | Accuracy | Macro F1 | Paramètres | Commentaire |
| --- | --- | --- | --- | --- |
| M0 IPS | | | | |
| M1 + A | | | | |
| M2 + A2 | | | | |
| Contrôle A seul | | | | doit rester ≈ 1/30 |
| Contrôle âge + genre | | | | doit rester ≈ 1/30 |
| M3 + pooling | | | | |
| M4 + canaux physiques | | | | |
| M4b + physiques + pooling | | | | |
| M5 + λ = 0 / 0.01 / 0.1 / 1 | | | | |
| M6 + λ = 0 / 0.01 / 0.05 / 0.1 | | | | |

### Bilan (32 folds)

| Modèle | Accuracy | Macro F1 | Acc par sujet (moy ± écart-type) | Paramètres |
| --- | --- | --- | --- | --- |
| M0 | | | | |
| M1 | | | | |
| M2 | | | | |
| M3 | | | | |
| M4 | | | | |
| M5 | | | | |
| M6 | | | | |
| M7 | | | | |

## Décisions prises en cours de route

| Date | Décision | Justification |
| --- | --- | --- |
| | λ retenu pour M5 | |
| | λ retenu pour M6 | |
| | composition de M7 | |

## Observations

- (à compléter : classes qui progressent ou régressent, effet de l'anthropométrie, écart
  entraînement/validation, coût en temps par fold)

## Fichiers produits

- `salidas/mesures.csv` — anthropométrie normalisée + variables A2 (Telechargement).
- `salidas/tp2_dataset.npz`, `tp2_dataset_meta.csv` — dataset du TP2 (TP2_Base).
- `salidas/tp2_comparacion_m0_m1_m2.csv`, `tp2_comparacion_m3_m4.csv`,
  `tp2_barrido_m5.csv`, `tp2_barrido_m6.csv`, `tp2_bilan_modelos.csv`,
  `tp2_bilan_por_clase.csv`, `tp2_bilan_por_sujeto.csv`, `tp2_bilan_cambio_por_clase.csv`.
- `graficos/tp2_medidas_*.png`, `tp2_regiones_verificacion.png`, `tp2_m3_regiones_marcha.png`,
  `tp2_m4_fuerzas.png`, `tp2_m4_tiempo.png`, `tp2_m6_firmas.png`, `tp2_bilan_confusion.png`.
