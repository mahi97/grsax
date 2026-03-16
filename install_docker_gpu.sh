#!/bin/bash
set -e

echo "=== Installing Docker Engine ==="
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

echo "=== Starting Docker daemon ==="
sudo service docker start

echo "=== Adding user to docker group ==="
sudo usermod -aG docker $USER

echo "=== Installing NVIDIA Container Toolkit ==="
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed "s#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g" | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

echo "=== Configuring Docker runtime for NVIDIA ==="
sudo nvidia-ctk runtime configure --runtime=docker
sudo service docker restart

echo "=== Verifying ==="
docker --version
nvidia-smi
echo "=== ALL DONE ==="
