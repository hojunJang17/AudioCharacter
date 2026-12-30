#!/bin/bash
# installs the torch-scatter wheel that matches the installed PyTorch version
TORCH_VERSION=$(python -c "import torch; print(torch.__version__)")
pip install torch-scatter -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}.html"
