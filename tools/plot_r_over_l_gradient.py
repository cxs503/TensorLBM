"""Plot the AD and FD comparison from a SUBOFF radius-to-length gradient receipt."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("outputs/suboff_ad/test_r_over_l_gradient_results.json"),
        help="gradient JSON written by tests/test_suboff_ad_r_over_l_gradient.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/suboff_ad/r_over_l_gradient_comparison.png"),
        help="destination for the generated plot",
    )
    args = parser.parse_args()

    results = json.loads(args.receipt.read_text(encoding="utf-8"))
    ad_grad = results["ad_grad"]
    fd_grad = results["fd_grad"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["AD", "FD"], [ad_grad, fd_grad], color=["blue", "orange"], alpha=0.7)
    ax.set_ylabel("d(Cd)/d(r_over_l)")
    ax.set_title(f"SUBOFF r_over_l Gradient Comparison (L={results['L']}, Re={results['Re']})")
    ax.axhline(y=fd_grad, color="red", linestyle="--", label=f"FD={fd_grad:.6f}")
    ax.text(0.5, ad_grad, f"AD={ad_grad:.6f}", ha="center", va="bottom")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(f"Plot saved to {args.output}")


if __name__ == "__main__":
    main()
