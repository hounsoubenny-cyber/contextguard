#!/usr/bin/env python3
"""Lance l'API et le frontend : `python run_api.py` depuis la racine du dépôt."""
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))  # le dossier du dépôt doit s'appeler « contextguard »
runpy.run_module("contextguard.api.run_api", run_name="__main__")
