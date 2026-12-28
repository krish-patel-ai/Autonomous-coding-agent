# Image that runs model-written code. Built once, used by sandbox.py:
#   docker build -t coding-agent-sandbox:latest sandbox/
# It holds only Python, the standard library and hypothesis (the AST
# validator rejects any other third-party import). sandbox.py adds the
# runtime restrictions: no network, read-only root, tmpfs /tmp, memory/CPU/pid
# limits, all capabilities dropped and no-new-privileges.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN pip install "hypothesis==6.100.0" \
    && groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --home-dir /tmp --no-create-home --shell /usr/sbin/nologin sandbox

USER 10001:10001
WORKDIR /tmp
CMD ["python", "-I", "-c", "print('sandbox ready')"]
