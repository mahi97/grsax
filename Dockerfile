FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1

# Install essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md LICENSE ./
COPY grsax/ grsax/
COPY run_gui.py ./
COPY examples/ examples/
COPY tests/ tests/
COPY environment.yml ./

# Install grsax with runtime and dev extras (split from JAX CUDA to reduce layer size)
RUN pip install --no-cache-dir -e ".[realtime,gui,dev]"

# Install JAX with CUDA 12 support (bundled CUDA libs via pip)
RUN pip install --no-cache-dir "jax[cuda12]"

# Expose GUI and WebSocket ports
EXPOSE 8080 9090

# Default: run the autonomous GUI demo with GPU
CMD ["python", "run_gui.py", "--gui-port", "8080", "--ws-port", "9090", "--control-blue", "coach", "--control-yellow", "coach", "--scenario", "full_11v11", "--proof-dir", "/app/proof/native-demo"]
