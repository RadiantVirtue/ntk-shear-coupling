import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

if __name__ == "__main__":
    for run in sys.argv[1:]:
        for path in Path(run).rglob("measure*.parquet"):
            if path.parent.name == "exploratory" or path.parent == Path(run):
                target = path.with_suffix(".csv.gz")
                if not target.exists():
                    pd.read_parquet(path).to_csv(target, index=False)
                    print("wrote", target)
