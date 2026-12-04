# Tox21 : 12 taches de toxicite, SVM / LGBM / GAT

## Lancer

```bash
pip install -r requirements.txt
python -m pytest tests                       # verifie l'installation (donnees factices, rapide)

python run.py train --model LGBM --seeds 10                      # defaut, validation seulement
python run.py tune  --model LGBM --trials 30                     # optimise sur la validation
python run.py train --model LGBM --seeds 10 --params best --test # run FINAL (seul a lire le test)
python analysis.py                                               # EDA + comparaison des modeles
```

Modeles : `SVM_Linear`, `SVM_Tanimoto`, `LGBM`, `GAT`. Splits : `deterministic`, `balanced_random`.

## Structure

| Fichier / dossier | Role |
|---|---|
| `config.py` | chemins et valeurs par defaut, definis une seule fois |
| `dataset.py` | `Data` : chargement, nettoyage, features, Gram Tanimoto, scaffolds, splits |
| `train.py` | `Run` + `Gaia.train` : entrainement sur plusieurs seeds |
| `evaluate.py` | AUC masquee, `evaluate_runs`, resume, sauvegarde / lecture des resultats |
| `models/` | un fichier par modele + `base.py` + registre `MODELS` |
| `optimizers/` | boucle Optuna generique (`base.py`) + un fichier fin par modele |
| `run.py` | lanceur : `train` / `tune` |
| `analysis.py` | EDA et comparaison (lit `results/`) |
| `tests/` | tests (graphes PyG factices, aucun telechargement) |

Dependances (jamais l'inverse) :
`config <- dataset <- evaluate <- models <- train <- optimizers <- run`

## Regles

- Le test n'est evalue que par `run.py train --test`. L'optimisation n'utilise que la validation.
- Un modele = `name`, `default_params`, `fit(data, idx_train, idx_val=None)`, `predict(data, idx)`.
- Ajouter un modele : `models/<m>.py` + registre `models/__init__.py` ; son optimiseur :
  `optimizers/<m>.py` + registre `optimizers/__init__.py`.
- Resultats : `results/{model}_{variant}_{split}_auc.csv`, `variant` = `default` ou `tuned`
  (les deux coexistent). Meilleurs parametres : `results/best_params/{model}_{split}.json`.
