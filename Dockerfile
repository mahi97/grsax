FROM python:3.10-slim

# Install essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md LICENSE ./
COPY grsax/ grsax/
COPY run_gui.py ./
COPY examples/ examples/

# Install grsax with all extras (split from JAX CUDA to reduce layer size)
RUN pip install --no-cache-dir -e ".[all]"

# Install JAX with CUDA 12 support (bundled CUDA libs via pip)
RUN pip install --no-cache-dir "jax[cuda12]"

# Expose GUI and WebSocket ports
EXPOSE 8080 9090

# Default: run the GUI server with GPU
CMD ["python", "run_gui.py", "--gui-port", "8080", "--ws-port", "9090", "--blue", "5", "--yellow", "5"]
