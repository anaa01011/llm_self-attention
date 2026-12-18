#!/usr/bin/env python3
"""Quick environment check script."""
import sys
print(f"Python {sys.version}")

try:
    import torch
    print(f"Torch {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Device: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("Torch not installed")

try:
    import sentencepiece
    print(f"SentencePiece: {sentencepiece.__version__}")
except ImportError:
    print("SentencePiece not installed")

try:
    import transformers
    print(f"Transformers: {transformers.__version__}")
except ImportError:
    print("Transformers not installed")

try:
    import numpy as np
    print(f"NumPy: {np.__version__}")
except ImportError:
    print("NumPy not installed")