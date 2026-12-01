# Validation sandbox for the docker runner: CPython 3.12 with pytest and its dependencies pinned to the
# versions in Halo's uv.lock, nothing else. Containers run with --network none, a read-only root, a
# tmpfs work dir, no capabilities and an unprivileged user.
# Build: docker build -f bugfix_rl/generator/runner.Dockerfile -t bugfix-rl-runner:1 bugfix_rl/generator
FROM python:3.12-slim
LABEL halo.owner=generator
RUN pip install --no-cache-dir --disable-pip-version-check \
        pytest==9.0.3 pluggy==1.6.0 iniconfig==2.3.0 packaging==26.3 pygments==2.20.0 \
    && useradd --create-home --uid 1000 runner
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER runner
WORKDIR /home/runner
