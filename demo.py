"""Небольшой пример генерации штрихов на CPU."""
import argparse
import json
from pathlib import Path
import tempfile
from uuid import uuid4
import xml.etree.ElementTree as ET

from hw.ml import OUTPUT, prepare, train
from hw.ml_render import evaluate, generate
from hw.synthetic import check_split, fixture

TEXT = "LiT TiL"


def check_result(folder):
    data = json.loads((folder/"generated.json").read_text(encoding="utf-8"))
    metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
    expected = [(i, c) for i, c in enumerate(TEXT) if c != " "]
    if data["text"] != TEXT or [(g["index"], g["char"]) for g in data["glyphs"]] != expected:
        raise ValueError("Нарушен порядок букв в generated.json.")
    if (not data["synthetic"] or not metrics["synthetic"] or metrics["split"] != "test"
            or metrics["total"] != 9 or metrics["epoch"] != data["epoch"]):
        raise ValueError("Метрики не соответствуют учебному примеру.")
    ns = "{http://www.w3.org/2000/svg}"
    svg = ET.parse(folder/"generated.svg").getroot()
    comparison = ET.parse(folder/"comparison.svg").getroot()
    if svg.tag != ns+"svg" or comparison.tag != ns+"svg" or not comparison.findall(".//"+ns+"path"):
        raise ValueError("Нет рисунка SVG.")
    for i, char in expected:
        group = svg.find(f".//{ns}g[@id='glyph-{i}']")
        if group is None or not group.findall(".//"+ns+"path"):
            raise ValueError(f"В SVG пропущена буква {char}.")
        if char == "i" and len(group.findall(".//"+ns+"circle")) != 1:
            raise ValueError("В SVG пропущена точка над i.")
    return metrics


def demo(output, *, epochs=60):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Переименование на том же диске делает видимым только полный результат.
    with tempfile.TemporaryDirectory(dir=output, prefix=".tmp-") as stage, tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source, prepared, run = root/"source", root/"prepared", root/"run"
        fixture(source)
        check_split(prepare(source, prepared, synthetic=True))
        train(prepared, run, epochs=epochs, device="cpu", verbose=False)
        checkpoint = run/"last.pt"
        files = Path(stage)/"files"
        generate(TEXT, checkpoint, files/"generated.svg", seed=17)
        evaluate(prepared, checkpoint, out=files)
        metrics = check_result(files)
        result = output/f"run-{uuid4().hex[:12]}"
        files.rename(result)
    print(f"{TEXT} · тестовых примеров {metrics['total']} · результаты {result}")
    print("Откройте generated.svg и comparison.svg.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT/"demo")
    demo(parser.parse_args(argv).out_dir)


if __name__ == "__main__":
    main()
