"""Make the toy template and offline client importable here and in spawned workers."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parents[1] / "templates" / "problem"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))  # spawn copies sys.path into OpenEvolve workers
