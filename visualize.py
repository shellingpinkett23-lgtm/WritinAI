import argparse
from pathlib import Path
from hw.store import ROOT, choose_page, load_page
from hw.render import render_page


def main():
    parser = argparse.ArgumentParser(description="Сохранить PNG непустой страницы.")
    parser.add_argument("--document")
    parser.add_argument("--page", type=int)
    parser.add_argument("--output", type=Path, default=ROOT/"output"/"handwriting_preview.png")
    args = parser.parse_args()
    doc, page = choose_page(args.document, args.page)
    rows = load_page(doc, page)
    print(doc, page, "· штрихов", len(rows), "·", render_page(rows, args.output))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
