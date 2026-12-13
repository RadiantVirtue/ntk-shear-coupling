import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

from src import pipeline

if __name__ == "__main__":
    run_dir = pipeline.run_confirm(allow_unfrozen="--allow-unfrozen" in sys.argv)
    print(run_dir)
