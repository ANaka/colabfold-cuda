"""Replay interleaved results with separate controls for four and five maps."""
import runpy
import sys
from pathlib import Path
if not __debug__:raise RuntimeError('Enable assertions')
root=Path(__file__).resolve().parent
base=runpy.run_path(str(root.parent/'qt16/replay.py'))
decode=base['decode']
analyze=base['analyze']
ORDER=('five','four','four','five','four','five','five','four')
KEYS=[f'{k:02d}-{arm}' for k,arm in enumerate(ORDER)]
def report(raw,show=True):
    assert list(raw)==KEYS and len(set(raw.values()))==8
    reference=None
    arms={'five':[],'four':[]}
    for k,(key,who) in enumerate(zip(KEYS,ORDER,strict=True)):
        ctrl,row=decode(raw[key].decode('ascii'),int(2<=k<6))
        if reference is None:reference=ctrl
        assert ctrl==reference and ctrl[1]==(('06e10ead0d8e2ce5','d34d3db1c522ece5'),)
        arms[who].append(row)
    result={}
    for who,rows in arms.items():
        if show:print(who+' maps')
        result[who]=analyze(rows,show)
    return result

if __name__=='__main__':
    if len(sys.argv)>2:raise SystemExit('usage: replay.py [log-directory]')
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else root/'raw'
    raw={key:(folder/(key+'.txt')).read_bytes() for key in KEYS}
    print('Paired gates',report(raw))
