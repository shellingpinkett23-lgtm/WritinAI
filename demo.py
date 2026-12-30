"""Небольшой пример генерации штрихов на CPU."""
import argparse
from pathlib import Path
import tempfile
from uuid import uuid4

from hw.ml import prepare, train
from hw.ml_render import evaluate, generate
from hw.synthetic import fixture


def demo(output):
    # Временные данные и веса отделены от пользовательского набора и результатов.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source, prepared, run = root/"source", root/"prepared", root/"run"
        fixture(source)
        prepare(source, prepared, synthetic=True)
        train(prepared, run, epochs=60, device="cpu", verbose=False)
        result = output/f"run-{uuid4().hex[:12]}"
        result.mkdir(parents=True)
        checkpoint = run/"last.pt"
        generate("LiT TiL", checkpoint, result/"generated.svg", seed=17)
        metrics = evaluate(prepared, checkpoint, out=result)
        print(f"Тестовых примеров: {metrics['total']}. Результаты: {result}")
        print("Откройте generated.svg и comparison.svg.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("output/demo"))
    args = parser.parse_args()
    demo(args.out_dir)
