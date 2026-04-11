"""
DataGuardian — Entry Point
Imports app from server/app.py following reference project pattern.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.app import app

__all__ = ["app"]
