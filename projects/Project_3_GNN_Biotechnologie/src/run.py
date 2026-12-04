"""Point d'entree du projet : lancer un modele ou son optimisation.

    # entrainer + evaluer (validation seulement) un modele, hyperparametres par defaut
    python run.py train --model LGBM --seeds 10

    # optimiser ses hyperparametres (Optuna, validation seulement) -> results/best_params/
    python run.py tune --model LGBM --trials 30

    # run FINAL : meilleurs parametres + evaluation du TEST (la seule commande qui le fait)
    python run.py train --model LGBM --seeds 10 --params best --test

Modeles : SVM_Linear, SVM_Tanimoto, LGBM, GAT. Splits : deterministic, balanced_random.
Le dataset est charge et nettoye UNE fois par commande. Sorties dans results/ (--results-dir).

L'optimisation ne touche jamais le test ; l'ordre recommande est donc : tune, puis
train --params best --test. Les resultats portent une `variant` ('default' ou 'tuned') :
les deux runs coexistent dans results/ au lieu de s'ecraser.
"""

import argparse
from pathlib import Path

from config import DEFAULT_SPLIT, N_SEEDS_TRAIN, RESULTS_DIR, SPLITS
from dataset import Data
from evaluate import evaluate_runs, plot_auc_per_task, save_results, summarize
from models import MODELS
from optimizers import OPTIMIZERS, get_optimizer_class, load_best_params
from train import Gaia


def cmd_train(args, data=None):
    res_dir = Path(args.results_dir)
    params, variant = None, "default"
    if args.params == "best":
        params = load_best_params(args.model, args.split, res_dir / "best_params")
        variant = "tuned"
        print(f"Meilleurs parametres charges : {params}")

    data = data if data is not None else Data()
    runs = Gaia(data).train(args.model, range(args.seeds), params, args.split)

    subsets = ("val", "test") if args.test else ("val",)
    df = evaluate_runs(data, runs, subsets=subsets, variant=variant)
    print(summarize(df).to_string(index=False))
    if not args.test:
        print("Test non evalue (ajoutez --test pour le run final).")

    if not args.no_save:
        save_results(df, runs, res_dir)
        fig_dir = res_dir / "figures"
        subset = subsets[-1]
        plot_auc_per_task(df, args.model, args.split, subset, variant,
                          out=fig_dir / f"{args.model}_{variant}_{args.split}_{subset}_auc_per_task.png")
        if args.model == "GAT":  # courbes d'entrainement : specifiques au reseau
            from models.gat import plot_all_seeds, save_history
            save_history(runs, res_dir / f"GAT_{variant}_{args.split}_history.csv")
            plot_all_seeds(runs, fig_dir / f"GAT_{variant}_{args.split}_training_all_seeds.png",
                           variant=variant)
    return df


def cmd_tune(args, data=None):
    res_dir = Path(args.results_dir)
    data = data if data is not None else Data()
    optimizer = get_optimizer_class(args.model)(
        data, split=args.split, n_trials=args.trials, n_seeds=args.seeds
    )
    return optimizer.optimize(out_dir=res_dir / "best_params")


def build_parser():
    parser = argparse.ArgumentParser(description="Tox21 : entrainer ou optimiser un modele.")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="entrainer et evaluer un modele sur plusieurs seeds")
    t.add_argument("--model", required=True, choices=list(MODELS))
    t.add_argument("--seeds", type=int, default=N_SEEDS_TRAIN, help="nombre de seeds")
    t.add_argument("--split", choices=SPLITS, default=DEFAULT_SPLIT)
    t.add_argument("--params", choices=("default", "best"), default="default",
                   help="hyperparametres par defaut, ou meilleurs trouves par `tune`")
    t.add_argument("--test", action="store_true",
                   help="evaluer aussi le TEST (run final uniquement)")
    t.add_argument("--no-save", action="store_true", help="ne rien ecrire dans results/")
    t.add_argument("--results-dir", default=str(RESULTS_DIR))
    t.set_defaults(func=cmd_train)

    u = sub.add_parser("tune", help="optimiser les hyperparametres (validation seulement)")
    u.add_argument("--model", required=True, choices=list(OPTIMIZERS))
    u.add_argument("--trials", type=int, default=None, help="nombre d'essais (defaut : budget du modele)")
    u.add_argument("--seeds", type=int, default=None, help="seeds par essai (defaut : budget du modele)")
    u.add_argument("--split", choices=SPLITS, default=DEFAULT_SPLIT)
    u.add_argument("--results-dir", default=str(RESULTS_DIR))
    u.set_defaults(func=cmd_tune)
    return parser


def main(argv=None, data=None):
    """`data` permet d'injecter un Data deja construit (tests) ; sinon il est charge ici."""
    args = build_parser().parse_args(argv)
    return args.func(args, data)


if __name__ == "__main__":
    main()
