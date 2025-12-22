#!/bin/bash
# =============================================================================
# SNN Knowledge Distillation Training Pipeline
# For RTX 4090 Linux Machine (24GB VRAM)
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  SNN Knowledge Distillation Pipeline  ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# =============================================================================
# CONFIGURATION - EDIT THESE PATHS
# =============================================================================
DATA_ROOT="${DATA_ROOT:-./data/UCF-FULL}"
CONFIG_FILE="${CONFIG_FILE:-configs/ucf101_config_4090.yaml}"
VENV_PATH="${VENV_PATH:-./venv}"

# =============================================================================
# Step 0: Setup Environment
# =============================================================================
echo -e "${YELLOW}[STEP 0] Setting up environment...${NC}"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}ERROR: Python3 not found. Please install Python 3.8+${NC}"
    exit 1
fi

# Check CUDA
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}ERROR: nvidia-smi not found. Please install NVIDIA drivers.${NC}"
    exit 1
fi

echo -e "${GREEN}  ✓ Python3 found: $(python3 --version)${NC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Create virtual environment if not exists
if [ ! -d "$VENV_PATH" ]; then
    echo -e "${YELLOW}  Creating virtual environment...${NC}"
    python3 -m venv "$VENV_PATH"
fi

# Activate venv
source "$VENV_PATH/bin/activate"
echo -e "${GREEN}  ✓ Virtual environment activated${NC}"

# Install requirements
echo -e "${YELLOW}  Installing requirements...${NC}"
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Install PyTorch with CUDA (if not already installed)
python3 -c "import torch; print(f'  ✓ PyTorch {torch.__version__} with CUDA {torch.version.cuda}')" 2>/dev/null || {
    echo -e "${YELLOW}  Installing PyTorch with CUDA...${NC}"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
}

# Install spikingjelly
python3 -c "import spikingjelly" 2>/dev/null || {
    echo -e "${YELLOW}  Installing SpikingJelly...${NC}"
    pip install spikingjelly
}

echo ""

# =============================================================================
# Step 1: Verify Dataset
# =============================================================================
echo -e "${YELLOW}[STEP 1] Verifying dataset...${NC}"

if [ ! -d "$DATA_ROOT" ]; then
    echo -e "${RED}ERROR: Data directory not found: $DATA_ROOT${NC}"
    echo -e "${RED}Please set DATA_ROOT environment variable or place data in ./data/UCF-FULL${NC}"
    exit 1
fi

# Check for CSV files
if [ ! -f "$DATA_ROOT/train.csv" ]; then
    echo -e "${RED}ERROR: train.csv not found in $DATA_ROOT${NC}"
    exit 1
fi

echo -e "${GREEN}  ✓ Dataset found at $DATA_ROOT${NC}"
echo ""

# =============================================================================
# Step 2: Verify GPU Memory
# =============================================================================
echo -e "${YELLOW}[STEP 2] Checking GPU memory...${NC}"

GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
echo -e "  GPU Memory: ${GPU_MEM} MB"

if [ "$GPU_MEM" -lt 20000 ]; then
    echo -e "${RED}WARNING: GPU has less than 20GB VRAM. Training may OOM.${NC}"
    echo -e "${YELLOW}  Consider reducing batch_size in config.${NC}"
fi

echo -e "${GREEN}  ✓ GPU check complete${NC}"
echo ""

# =============================================================================
# Step 3: Run Training Pipeline
# =============================================================================
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Starting Full Training Pipeline      ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Create output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="experiments/ucf101_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR/logs"

echo -e "${YELLOW}  Output directory: $OUTPUT_DIR${NC}"
echo ""

# Run the pipeline
echo -e "${GREEN}[RUNNING] python run_full_pipeline.py --config $CONFIG_FILE${NC}"
echo ""

python3 run_full_pipeline.py \
    --config "$CONFIG_FILE" \
    --dataset ucf101 \
    2>&1 | tee "$OUTPUT_DIR/logs/pipeline.log"

# =============================================================================
# Step 4: Summary
# =============================================================================
echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Training Complete!                   ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Results saved to: ${GREEN}$OUTPUT_DIR${NC}"
echo ""
echo -e "Next steps:"
echo -e "  1. Check logs:     ${YELLOW}less $OUTPUT_DIR/logs/pipeline.log${NC}"
echo -e "  2. View results:   ${YELLOW}cat $OUTPUT_DIR/SUMMARY_REPORT.md${NC}"
echo -e "  3. TensorBoard:    ${YELLOW}tensorboard --logdir=runs${NC}"
echo ""
