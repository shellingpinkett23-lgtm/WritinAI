# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1

COPY requirements-linux.lock ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --disable-pip-version-check --require-hashes -r requirements-linux.lock && \
    python -m pip check && \
    python -c "import torch; assert torch.version.cuda is None; print(torch.__version__)"

COPY *.py config.json requirements.txt ./
COPY hw/ hw/
COPY tests/ tests/
CMD ["python", "app.py", "demo"]
