"""Repeat the CPU-only comparison with the local CUDA toolchain."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reverse', action='store_true', help='use the second schedule')
args = parser.parse_args()
for tool in ('ptxas', 'nvlink', 'cuobjdump'):
    if not shutil.which(tool):
        parser.error(f'{tool} missing from PATH')
with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp)
    for name in ['A.py', 'C.py', 'E.py', 'Q.py', 'generate.py', 'measure.py']:
        shutil.copyfile(here / name, target / name)
    (target / 'order.txt').write_text('b' if args.reverse else 'a')
    subprocess.run([sys.executable, '-IBS', 'measure.py'], cwd=target, check=True)
