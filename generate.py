"""Generate SVG and editable JSON from a trained character model."""
import argparse
import pickle
from pathlib import Path

from hw.ml import CHECKPOINTS, OUTPUT
from hw.ml_render import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS/"last.pt")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT/"generated.svg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=.18)
    args = parser.parse_args()
    result = generate(args.text, args.checkpoint, args.output, args.seed, args.temperature)
    if result["synthetic"]:
        print("ВНИМАНИЕ: синтетические данные для теста, не личный почерк.")
    print(args.output, args.output.with_suffix(".json"), sep="\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError) as e:
        raise SystemExit(f"Генерация не выполнена: {e}")
