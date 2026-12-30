"""Run an isolated end-to-end test. No personal data read, written or inferred."""
import argparse
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from hw.ml import check_checkpoint, dump, prepare, save_text, train
from hw.ml_render import evaluate, generate
from hw.synthetic import check_split, fixture


def smoke(out, epochs=3):
    root = Path(out)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Для синтетики укажите новую или пустую папку.")
    source, prepared, run = root/"SYNTHETIC", root/"prepared", root/"checkpoints"
    fixture(source)
    save_text(root/"SYNTHETIC_ONLY.txt",
              "Искусственные ломаные L, T, i для проверки кода.\n"
              "Личные конспекты и разметка в этом запуске не использовались.\n")
    m = prepare(source, prepared, synthetic=True)
    check_split(m)
    train(prepared, run, epochs=epochs, verbose=False)
    checkpoint = run/"last.pt"
    before = check_checkpoint(checkpoint)
    train(prepared, run, epochs=1, resume=checkpoint, verbose=False)
    after = check_checkpoint(checkpoint)
    if (not before["synthetic"] or not after["synthetic"] or before["epoch"] != epochs
            or after["epoch"] != before["epoch"]+1
            or before["manifest_sha256"] != after["manifest_sha256"]):
        raise RuntimeError("Некорректное продолжение обучения.")
    result = generate("LiT TiL", checkpoint, root/"generated.svg", seed=17)
    if "".join(c["char"] for c in result["glyphs"]) != "LiTTiL":
        raise RuntimeError("Изменился порядок символов.")
    metrics = evaluate(prepared, checkpoint, out=root)
    for name in ("generated", "comparison"):
        ET.parse(root/(name+".svg"))
    report = {"synthetic": True, "split": m["counts"], "checkpoint": after,
              "test": metrics, "resumed": True, "xml": "OK"}
    save_text(root/"smoke.json", json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="Сохранить синтетический тест в новой папке")
    parser.add_argument("--epochs", type=int, default=3, help="Число эпох до проверки resume (+1)")
    args = parser.parse_args()
    if args.out_dir:
        result = smoke(args.out_dir, args.epochs)
    else:
        with tempfile.TemporaryDirectory() as temp:
            result = smoke(temp, args.epochs)
    print("SYNTHETIC smoke OK", dump(result))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as e:
        raise SystemExit(f"Сбой теста: {e}")
