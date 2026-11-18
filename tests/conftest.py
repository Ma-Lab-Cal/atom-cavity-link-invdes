"""Make the package importable from a source checkout without installing it."""
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
if _SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_SRC))
