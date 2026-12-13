import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

from src import pipeline

if __name__ == "__main__":
    run_dir, summary = pipeline.run_pilot()
    pipeline.analyse(run_dir)
    print(run_dir)
    print(summary)
