"""Re-execute every notebook of the study in order and save the outputs in place.

Usage (from the repository root):
    python run_all.py            # Q1 -> Q5
    python run_all.py Q3 Q4      # only the notebooks whose names start with these prefixes

Order matters: Q1 writes the fixed Adult split used by Q2, Q4 and Q5; Q2 and Q4 write
the tuned settings that Q4 and Q5 read. All randomness is seeded (SEED = 463 in
src/common.py), so a re-run reproduces the saved tables and figures up to small
differences in the timing columns.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("Q*.ipynb"))


def main(prefixes):
    selected = [nb for nb in NOTEBOOKS if not prefixes or nb.name.startswith(tuple(prefixes))]
    if not selected:
        sys.exit(f"no notebook matches {prefixes}")
    for path in selected:
        print(f"running {path.name} ...", flush=True)
        t0 = time.time()
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        nbformat.write(nb, path)
        print(f"  done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
