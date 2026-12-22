"""Build the main-text figures and tables from local measurements."""
import argparse
from pathlib import Path
from . import figures, metrics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root.resolve()
folder = root / "report"
folder.mkdir(exist_ok=True)
figures.figure4(metrics.latency(root, folder), folder)
figures.figure5(metrics.kernel(root, folder), folder)
figures.figure6(metrics.reduce_recall(root, folder, "recall"), folder)
metrics.quality(root, folder)
metrics.routing(root, folder)
for result in sorted(folder.iterdir()):
    print(result)
