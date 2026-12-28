"""Replay scheduling assertions against the captured callback events. No compilers."""
from pathlib import Path
import json,runpy,sys

def main():
    here=Path(__file__).resolve().parent
    check=runpy.run_path(str(here/'measure.py'))['verify']
    data=iter(map(json.loads,(here/'traces.jsonl').read_text().splitlines()))
    assert next(data)[0]=='env'
    for tag in ['tool']*5+['source']:
        assert next(data)[0]==tag
    outputs=set()
    for case in ['three','seven','serial','retry','discovery','ready']:
        for arm in 'AB':
            tag,k,variant,n,jobs,events=next(data)
            assert (tag,k,variant)==('trace',case,arm)
            score=check(events,arm,jobs,n,case)
            result=next(data)
            assert result[:4]==['check',case,arm,score]
            outputs.add(result[4])
            print(case,arm,'peak, overlapping reads, compiles, reads',*score)
    assert len(outputs)==1 and next(data)[0]=='ok' and next(data,None) is None

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    main()
