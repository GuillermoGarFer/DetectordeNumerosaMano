"""Imprime versiones y aceleradores disponibles para registrar el entorno."""
import json
import platform
from importlib.metadata import version
import torch

if __name__ == "__main__":
    print(json.dumps({"python": platform.python_version(),
        "hardware": "CUDA" if torch.cuda.is_available() else
                    "MPS" if torch.backends.mps.is_available() else "CPU",
        "versiones": {p: version(p) for p in ("torch", "pandas", "numpy", "httpx", "pydantic")}},
        indent=2))
