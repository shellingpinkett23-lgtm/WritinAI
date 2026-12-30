"""Train or continue a single-character GRU. Epoch count is additional on resume."""
import argparse
import pickle
from pathlib import Path

from hw.ml import CHECKPOINTS, PREPARED, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--run-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    metrics = train(args.prepared, args.run_dir, args.epochs, args.batch, args.seed, args.device, args.resume)
    if metrics["val"] is None:
        print("Нет известных символов в val. Валидация и выбор best.pt пропущены.")
    print("Чекпойнт:", args.run_dir/"last.pt")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError) as e:
        raise SystemExit(f"Обучение не выполнено: {e}")
