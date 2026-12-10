"""Plot the training premium distribution used in the paper."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("rerun/training_premiums.png"))
    args = parser.parse_args()

    data = pd.read_csv(args.base / "data/heston_puts.csv")
    split = pd.read_csv(args.base / "results/split.csv")
    train_ids = split.loc[split.split == "train", "row_id"]
    premium = 100 * data.set_index("row_id").loc[train_ids, "premium"]
    cutoffs = premium.quantile([1 / 3, 2 / 3])

    fig, ax = plt.subplots(figsize=(8.0, 2.75), layout="constrained")
    ax.hist(premium, bins=55, color="#366589")
    for value in cutoffs:
        ax.axvline(value, color="#9b431f", linestyle="--", linewidth=1.4)
    ax.set(xlabel="Early exercise premium (cents per underlying unit)",
           ylabel="Training contracts", xlim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=240)


if __name__ == "__main__":
    main()
