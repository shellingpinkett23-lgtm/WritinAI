"""Локальный редактор. Клиент передаёт только выбор и метку, геометрию проверяет сервер."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import tempfile
from threading import RLock
import webbrowser

from . import store
from .segmentation import suggest

LEVELS = ("char", "word", "line", "formula", "fragment")


def extent(strokes):
    xs, ys, _ = zip(*(pt for s in strokes for pt in s["points"]))
    return [min(xs), min(ys), max(xs), max(ys)]


def belongs(record, doc, page):
    return record["document"] == doc and record["page"] == page


class Editor:
    """Снимок аннотаций одной сессии. В памяти только одна страница и 50 обратных операций."""

    def __init__(self, doc=None, page=None):
        self.lock = RLock()
        self.dataset = store.DS / store.STROKES
        self.fingerprint = self.signature()
        self.docs = store.catalog()
        if not self.docs:
            raise ValueError("Нет страниц со штрихами. Сначала запустите extract_strokes.py.")
        self.doc = next(iter(self.docs)) if doc is None else doc
        if self.doc not in self.docs:
            raise ValueError("Доступные документы: " + ", ".join(self.docs))
        self.page = self.docs[self.doc][0] if page is None else page
        self.check_page(self.doc, self.page)
        self.records = store.read_annotations()
        self.cached = None
        self.history = deque(maxlen=50)
        self.version = 0

    def signature(self):
        try:
            st = self.dataset.stat()
        except FileNotFoundError:
            raise ValueError("Нет dataset/strokes.jsonl.gz. Сначала запустите extract_strokes.py.") from None
        return st.st_size, st.st_mtime_ns, st.st_ino

    def check_page(self, doc, page):
        if not (isinstance(doc, str) and type(page) is int and page in self.docs.get(doc, ())):
            raise ValueError("Недоступная страница. Проверьте документ и номер страницы.")

    def load(self, doc, page):
        if self.cached != (doc, page):
            strokes = store.load_page(doc, page)
            if not strokes:
                raise ValueError("На странице нет штрихов.")
            self.suggestions = suggest(strokes)
            self.strokes = strokes
            self.cached = (doc, page)

    def state(self, doc, page):
        return dict(document=doc, page=page, version=self.version, undo=bool(self.history),
                    records=[dict(a, index=i) for i, a in enumerate(self.records) if belongs(a, doc, page)])

    def get_record(self, doc, page, index):
        if type(index) is int and 0 <= index < len(self.records) and belongs(self.records[index], doc, page):
            return self.records[index]
        raise ValueError("Запись недоступна на этой странице.")

    def make_record(self, doc, page, req, index):
        prior = {} if index is None else self.get_record(doc, page, index)
        level, label, verified = (req.get(k) for k in ("level", "label", "verified"))
        if level not in LEVELS or type(verified) is not bool:
            raise ValueError("Проверьте тип и статус разметки.")
        if not isinstance(label, str) or not label.strip() or len(label) > 8192:
            raise ValueError("Введите текст или LaTeX длиной до 8192 знаков.")
        label = label.strip()
        if level == "char" and (len(label) != 1 or not label.isprintable()):
            raise ValueError("Для символа введите один печатный знак, например α. Для LaTeX выберите формулу.")
        ids = req.get("stroke_ids")
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError("Выделите штрихи на странице.")
        wanted = set(ids)
        self.load(doc, page)
        selected = [s for s in self.strokes if s["stroke_id"] in wanted]
        if len(selected) != len(ids):
            raise ValueError("Повторяющийся или отсутствующий штрих.")
        parent = req.get("parent")
        if parent is not None:
            source = self.get_record(doc, page, parent)
            if (index is not None or level != "char" or source.get("level") == "char"
                    or not wanted.issubset(source["stroke_ids"])):
                raise ValueError("Выделите только штрихи одного знака внутри исходного фрагмента.")
        for i, other in enumerate(self.records):
            if i == index or not belongs(other, doc, page):
                continue
            if (level == "char" and verified and other.get("level") == "char"
                    and other.get("verified") is True and wanted.intersection(other["stroke_ids"])):
                raise ValueError(f"Есть общие штрихи с подтверждённым знаком «{other['label']}». Исправьте выделение.")
            if level == other.get("level", "fragment") and wanted == set(other["stroke_ids"]):
                raise ValueError("Такая группа уже сохранена. Откройте её в списке меток для правки.")
        if prior.get("source") == "starter_review_v1":
            prior = dict(prior, source="manual")
        return dict(prior, document=doc, page=page, level=level, label=label, verified=verified,
                    bbox=extent(selected), stroke_ids=[s["stroke_id"] for s in selected])

    def request(self, action, req):
        with self.lock:
            if self.signature() != self.fingerprint:
                raise ValueError("Датасет изменён. Перезапустите редактор.")
            if action == "/init":
                current = store.read_annotations()
                if current != self.records:
                    self.records = current
                    self.history.clear()
                    self.version += 1
                return dict(docs=list(self.docs.items()), document=self.doc, page=self.page)
            doc, page = req.get("document"), req.get("page")
            self.check_page(doc, page)
            if action == "/page":
                self.load(doc, page)
                return dict(self.state(doc, page), strokes=self.strokes, suggestions=self.suggestions)
            if type(req.get("version")) is not int or req["version"] != self.version:
                raise ValueError("Метки изменены в другой вкладке. Обновите страницу.")
            rows = self.records.copy()
            index = req.get("index")
            if action == "/save":
                new = self.make_record(doc, page, req, index)
                if index is None:
                    undo = (doc, page, "remove", len(rows), None)
                    rows.append(new)
                else:
                    undo = (doc, page, "replace", index, rows[index])
                    rows[index] = new
            elif action == "/delete":
                self.get_record(doc, page, index)
                undo = (doc, page, "insert", index, rows.pop(index))
            elif action == "/undo" and self.history:
                doc, page, op, index, old = self.history[-1]
                if op == "remove":
                    rows.pop(index)
                elif op == "insert":
                    rows.insert(index, old)
                else:
                    rows[index] = old
            else:
                raise ValueError("Действие недоступно.")
            store.save_annotations(rows, self.records)
            if action == "/undo":
                self.history.pop()
            else:
                self.history.append(undo)
            self.records = rows
            self.version += 1
            return self.state(doc, page)


def create_server(editor):
    secret = secrets.token_urlsafe(32)
    template = Path(__file__).with_name("editor.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # Не журналируем ключ сессии и имена файлов.

        def setup(self):
            super().setup()
            self.connection.settimeout(20)

        def reply(self, body, status=200, nonce=None):
            data = (body if nonce else json.dumps(body, ensure_ascii=False, allow_nan=False)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if nonce else "application/json") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; "
                             f"script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; connect-src 'self'; img-src data:")
            try:
                self.end_headers()
                self.wfile.write(data)
            except (ConnectionError, TimeoutError):
                self.close_connection = True

        def do_GET(self):
            if self.headers.get("Host") != host or self.path != "/" + secret:
                return self.reply({"error": "Нет доступа."}, 403)
            nonce = secrets.token_urlsafe(24)
            self.reply(template.replace("__CSP_NONCE__", nonce), nonce=nonce)

        def do_POST(self):
            if (self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host
                    or self.headers.get("X-Editor-Key") != secret or self.headers.get_content_type() != "application/json"):
                return self.reply({"error": "Нет доступа."}, 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000:
                    raise ValueError("Неверный размер запроса.")
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("Неверный запрос.")
                self.reply(editor.request(self.path, req))
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                self.reply({"error": str(exc)}, 400)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{server.server_port}"
    return server, f"http://{host}/{secret}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальный редактор рукописных штрихов")
    parser.add_argument("--document", help="Имя документа целиком")
    parser.add_argument("--page", type=int, help="Номер страницы, начиная с 1")
    parser.add_argument("--no-browser", action="store_true", help="Только показать адрес")
    parser.add_argument("--demo", action="store_true", help="Открыть временный пример L, T, i")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            from .synthetic import fixture
            with tempfile.TemporaryDirectory() as temp:
                original = store.DS
                try:
                    store.DS = Path(temp)/"example"
                    fixture(store.DS, verified=False)
                    print("Учебный пример. Изменения действуют до закрытия редактора.")
                    serve(args)
                finally:
                    store.DS = original
        else:
            serve(args)
    except KeyboardInterrupt:
        print("\nРедактор остановлен.")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка редактора: {exc}\n")


def serve(args):
    editor = Editor(args.document, args.page)
    server, url = create_server(editor)
    with server:
        print("Личный адрес редактора на этом компьютере (не публикуйте):", url,
              "\nДля завершения нажмите Ctrl+C в терминале после сохранения.", flush=True)
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except (webbrowser.Error, OSError):
                print("Откройте указанный адрес в браузере.")
        server.serve_forever()
