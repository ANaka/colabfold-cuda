"""Recalculate the recorded results and check the proposed source. No toolkit or compiler needed."""
import hashlib,runpy,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
def run(*args):
    subprocess.run([sys.executable,'-IBS',*args],cwd=here,check=True)
if not __debug__:raise RuntimeError('use assertions')
assert hashlib.sha256((here.parent/'warp-split.py').read_bytes()).hexdigest()=='cb5e4b9c265b57eb68e5f94061be8af2c2cf3059561e4afbd926909278e26b0a'
run('independent/relink/test_relink.py','../warp-split.py')
run('independent/score-host05/test_text.py')
run('host05/score.py','host05/run01a/results.jsonl','host05/run01b/results.jsonl')
review=runpy.run_path(str(here/'independent/score-host05/replay.py'))
result=review['aggregate'](*(review['read'](r) for r in ['run00a','run01a','run01b']))
assert result['primary_wall']
for k,case in result['cases'].items():
    print(k,'Independent elapsed saving (%)',round(float(case['wall']['AB']['pct']),3))
assert set(result['cross_guest_changes'])=={k+'_object_bytes' for k in ('mid','wide','small')}
print('Fresh original parents have different side object hashes across guests. Each copy matched its own parent.')
run('bytes05/score.py','bytes05/run01a/results.jsonl')
run('pressure05/score.py','pressure05/run01a/results.jsonl')
