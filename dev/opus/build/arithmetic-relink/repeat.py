"""Build and inspect generated addition kernels. No GPU or model needed."""
from pathlib import Path
import argparse,platform,shutil,subprocess,sys,tempfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode',choices=('direct','cached'))
parser.add_argument('--reverse',action='store_true')
args=parser.parse_args()
if platform.system()!='Linux' or platform.machine()!='aarch64':
    parser.error('The host object checks target the measured AArch64 Linux layout only.')
for tool in ('nvcc','cuobjdump','g++','nm','readelf'):
    if not shutil.which(tool):
        parser.error('Missing '+tool)
source=Path(__file__).resolve().parent / args.mode
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    for script in ('measure.py','bench.py','audit.py'):
        shutil.copyfile(source/script,root/script)
    (root/'order.txt').write_text('b' if args.reverse else 'a')
    subprocess.run([sys.executable,'-IBS','measure.py'],cwd=root,check=True)
