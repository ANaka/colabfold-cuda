"""Reconstruct the measurements offline. Pass trusted baseline warp-split.py for extra differential tests."""
import hashlib,json,runpy,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
compiled=here.parent/'warp-split.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__:raise ValueError('enable assertions')
assert sha(compiled)=='4537f4add65f55d5c269b8d3da0082334ad7d29e701557eb02c5eb968ca6d3d2'
for sides,folder in [(24,'final10'),(10,'ten10'),(2,'two10')]:
    p=here/folder
    print('Sides',sides)
    check=runpy.run_path(str(here/'independent'/('score-'+folder)/'replay.py'))
    assert json.loads(subprocess.check_output([sys.executable,'-IBS',p/'fixtures.py']))==json.loads((p/'fixtures.json').read_bytes())
    results=[check['read'](k) for k in ['run10a','run11a','run11b']]
    summary=check['reduce'](*results)
    assert summary['wall']['eligible']
    for k in check['CASES']:
        x=summary['wall']['cases'][k]
        print(k,'paired wall saving (%)',round(float(x['AB']['pct']),3),'wins',x['AB']['wins'],'pass',x['passes'])
    subprocess.run([sys.executable,'-IBS',p/'score.py',p/'run11a/results.jsonl',p/'run11b/results.jsonl'],check=True,stdout=subprocess.DEVNULL)
if sys.argv[1:]:
    baseline=Path(sys.argv[1]).resolve()
    assert sha(baseline)=='3ae2d05920f975213f221030181afd583f845d31ca77d1542958845a3ec6668b'
    assert sha(baseline.with_name('warp-pins.py'))==sha(compiled.with_name('warp-pins.py'))=='4a48baae74d92779ac04e7a33f6b3dfe0389a01489d5f56d1fe71dbbbdfef890'
    for test in ['test_args.py','test_group.py']:
        subprocess.run([sys.executable,'-IBS','-Werror',here/'tests'/test,baseline,compiled],check=True,stdout=subprocess.DEVNULL)
