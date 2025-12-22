#!/bin/bash
# Quick setup script for new machine
# Usage: source scripts/setup.sh

set -e

echo "Setting up SNN-KD environment..."

# Create venv
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install spikingjelly tensorboard

echo ""
echo "Setup complete! Activate with: source venv/bin/activate"
echo "Then run: ./scripts/run_training.sh"
