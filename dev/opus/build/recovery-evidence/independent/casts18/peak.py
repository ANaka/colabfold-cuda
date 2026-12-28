"""Traced Python allocations within a cold registration parse. Excludes the input text."""
from pathlib import Path
import gc, re, runpy, sys, tracemalloc
helper=runpy.run_path(str(Path(__file__).with_name("test_casts.py")))
def check(parsers,case,period,count):
    pairs=[]
    for i in range(count):
        args=f'const Value{i%period:05d}, const int *, unsigned long, double'
        proto=args if case=='equal' else args.replace(',', ' &,',1)
        pairs.append((args,proto))
    text,expected=helper['fixture'](pairs,count-17)
    for key,parse in zip('AB',parsers):
        re.purge()
        gc.collect()
        tracemalloc.start()
        result=parse(text)
        retained,high=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert result==expected
        del result
        print(case,key,period,count,retained,high)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    parsers=[helper['load'](f)['_parse_entries'].__wrapped__ for f in sys.argv[1:]]
    print('mode version period count retained_bytes peak_bytes')
    for mode,p in [('equal',64),('refs',64),('near',129),('churn',257),('unique',11585)]:check(parsers,mode,p,11585)
