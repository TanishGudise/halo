FROM python:3.12-slim
LABEL halo.owner=heldout-indep
RUN pip install --no-cache-dir pytest==8.3.4 && mkdir -p /workspace
ENV PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /workspace
