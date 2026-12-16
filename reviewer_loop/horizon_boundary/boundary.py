"""Compatibility imports for the Scania horizon audit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from preprocessing.scania_survival import absolute_target, administrative_label

__all__ = ["absolute_target", "administrative_label"]
