"""Record entry and exit of compiler and read callbacks. No changes to compiler sources."""
from pathlib import Path
import json
import runpy
import sys
import threading
import time

target=Path(sys.argv[1]).resolve(strict=True)
out=Path(sys.argv[2])
sys.argv=[str(target),*sys.argv[3:]]
events=[]
t0=time.monotonic_ns()


def observe(frame,event,arg):
    code=frame.f_code
    if (event in ("call","return") and code.co_name in ("compile_part","scan") and
            code.co_filename==str(target)):
        d=frame.f_locals
        events.append([time.monotonic_ns()-t0,code.co_name,event,d["i"],d["probe"],threading.get_ident()])


try:
    threading.setprofile(observe)
    runpy.run_path(str(target),run_name="__main__")
finally:
    threading.setprofile(None)
    out.write_text(json.dumps([t0,sorted(events)]))
