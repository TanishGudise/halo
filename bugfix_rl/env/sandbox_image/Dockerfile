# The bugfix sandbox image for Baseten (imported once as sandbox/bugfix-pytest:<tag>) or Modal (image: <registry ref>):
# Python 3.12, bash and the pinned pytest; runs as root, as both backends require.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
COPY requirements.txt /tmp/bugfix-requirements.txt
RUN pip install --no-cache-dir --no-deps --require-hashes -r /tmp/bugfix-requirements.txt \
 && rm /tmp/bugfix-requirements.txt \
 && python3 -m pytest --version
