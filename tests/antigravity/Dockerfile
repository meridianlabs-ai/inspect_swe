FROM python:3.12-bookworm

# The adapter uses an SDK that is already importable, so the sandbox itself needs no network.
RUN pip install --no-cache-dir google-antigravity==0.1.7

CMD ["tail", "-f", "/dev/null"]
