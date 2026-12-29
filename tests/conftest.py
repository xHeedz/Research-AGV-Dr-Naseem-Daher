"""Makes the packages and scripts of the repository importable from the tests."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.dirname(__file__)]
