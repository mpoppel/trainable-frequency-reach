"""Execute the notebooks in place, in order.

    python tools/run_notebooks.py                      # all four, sec4 -> sec7
    python tools/run_notebooks.py sec5_one_line_to_grid.ipynb ...   # only these (name or path)

Works from any working directory. Each notebook is saved with its outputs, also when a cell fails (the error is then
in the notebook); the remaining notebooks still run.
"""
import sys, time, nbformat
from pathlib import Path
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parent.parent          # supplement root
NBDIR = ROOT / "notebooks"
args = sys.argv[1:]
paths = [NBDIR / Path(a).name for a in args] if args else sorted(NBDIR.glob("sec*.ipynb"))
if not paths:
    sys.exit(f"no notebooks found in {NBDIR}")
print("python:", sys.executable, "\nsupplement root:", ROOT, flush=True)
failed = []
for p in paths:
    t = time.time(); nb = nbformat.read(p, as_version=4)
    print(f"{p.name}: running ...", flush=True)
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NBDIR)}}).execute()
        status = "ok"
    except CellExecutionError as e:
        status = "FAILED (error output saved in the notebook)"; failed.append(p.name)
        print(str(e).strip().splitlines()[-1], flush=True)
    nbformat.write(nb, p); print(f"{p.name}: {status} in {time.time() - t:.0f}s", flush=True)
sys.exit(1 if failed else 0)
