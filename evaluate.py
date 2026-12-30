"""Evaluate held-out examples and draw a comparison sheet."""
import argparse
import pickle
from pathlib import Path

from hw.ml import CHECKPOINTS, OUTPUT, PREPARED, dump
from hw.ml_render import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS/"last.pt")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = evaluate(args.prepared, args.checkpoint, args.split, args.out_dir)
    print(dump(result))
    print(args.out_dir/"metrics.json", args.out_dir/"comparison.svg", sep="\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError) as e:
        raise SystemExit(f"Оценка не выполнена: {e}")
