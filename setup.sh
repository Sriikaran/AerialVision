#!/bin/bash

echo "==================================================="
echo "    AerialVision Automated Setup (Linux/macOS)     "
echo "==================================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null
then
    echo "[ERROR] Python3 is not installed or not added to your PATH."
    echo "Please install Python 3.8+ and try again."
    exit 1
fi

# Create Virtual Environment
echo "[1/3] Creating Python Virtual Environment (venv)..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Virtual environment created successfully."
else
    echo "Virtual environment already exists. Skipping creation."
fi

# Activate and install requirements
echo ""
echo "[2/3] Installing Dependencies..."
source venv/bin/activate
pip install --upgrade pip

if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    echo "[WARNING] requirements.txt not found!"
fi

# Ensure Hugging Face CLI is installed
pip install -U "huggingface_hub[cli]"

echo ""
echo "[3/3] Setup Complete!"
echo ""
echo "To download the master dataset, run the following command in your terminal:"
echo "huggingface-cli download srikarannn/AerialVision-Dataset --local-dir data/master_dataset --repo-type dataset"
echo ""
echo "To activate your environment in the future, run:"
echo "source venv/bin/activate"
echo ""
