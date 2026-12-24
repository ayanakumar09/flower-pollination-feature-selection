"""Command line entry point.

    python src/run.py --objective accuracy --estimator rf --iterations 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fpa import flower_pollination, seed_population_with_top_features
from objectives import accuracy_cost, domain_cost, mutual_information

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "fake_news_dataset.csv"


#: Columns that are identifiers rather than features.
ID_COLUMNS = ["id"]


def load(path: Path, target_col: str = "label") -> tuple[pd.DataFrame, pd.Series]:
    """Read the CSV and split it into numeric features and an encoded target."""
    df = pd.read_csv(path)
    target = df[target_col].astype("category").cat.codes
    numeric = df.select_dtypes(include=[np.number]).copy()
    features = numeric.drop(columns=[target_col, *ID_COLUMNS], errors="ignore")
    return features, target


def main() -> None:
    parser = argparse.ArgumentParser(description="Feature selection with the Flower Pollination Algorithm")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--objective", choices=["domain", "accuracy"], default="accuracy")
    parser.add_argument("--estimator", choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--flowers", type=int, default=20, help="population size n")
    parser.add_argument("--switch", type=float, default=0.8, help="switch probability p")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--lam", type=float, default=1.5, help="Levy exponent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mi-init", type=int, default=0, metavar="K",
                        help="seed the population with the top K features by mutual information")
    parser.add_argument("--plot", type=Path, default=None, help="write the convergence curve here")
    args = parser.parse_args()

    features, target = load(args.data)
    print(f"{features.shape[0]} rows, {features.shape[1]} numeric features")

    mi = mutual_information(features, target)

    if args.objective == "domain":
        cost = domain_cost(features, mi)
    else:
        cost = accuracy_cost(features, target, estimator=args.estimator)

    init = None
    if args.mi_init:
        top = sorted(mi, key=mi.get, reverse=True)[: args.mi_init]
        init = seed_population_with_top_features(
            args.flowers, features.shape[1], [features.columns.get_loc(c) for c in top]
        )
        print(f"seeded with top {args.mi_init} by mutual information: {top}")

    result = flower_pollination(
        cost_fn=cost,
        n_features=features.shape[1],
        n_flowers=args.flowers,
        p=args.switch,
        iterations=args.iterations,
        lam=args.lam,
        init_population=init,
        seed=args.seed,
    )

    print("\nselected features:")
    for name in result.selected(features.columns):
        print(f"  {name}")
    print(f"\nfinal objective value: {result.best_cost:.6f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(9, 5))
        plt.plot(result.fitness_history, marker="o", markersize=3)
        plt.title("FPA convergence")
        plt.xlabel("iteration")
        plt.ylabel("objective value")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(args.plot, dpi=150)
        print(f"convergence curve written to {args.plot}")


if __name__ == "__main__":
    main()
