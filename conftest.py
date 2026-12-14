"""Test bootstrap matching the package alias used by the Streamlit app."""
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parent
if "ai_quant" not in sys.modules:
    package = types.ModuleType("ai_quant")
    package.__path__ = [str(ROOT)]
    package.__package__ = "ai_quant"
    sys.modules["ai_quant"] = package
