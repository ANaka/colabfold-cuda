"""Fixed-capacity, two-stage scheduler for independent compiler fixtures."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from heapq import heappop, heappush
from time import monotonic_ns as clock

def schedule(n,workers,overlap,build,inspect):
    if n<=0 or workers<=0:
        raise ValueError('Positive file and worker counts required')
    ready=[]
    index=0
    compiled=0
    active={}
    results={}
    problems={}
    failed_build=False
    events=[]
    def submit(phase,i,fn):
        sent=clock()
        def action():
            start=clock()
            try:
                return fn(i)
            finally:
                events.append((phase,i,sent,start,clock()))
        active[pool.submit(action)]=(phase,i)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            # Reserve every available slot for any as-yet-undispatched compiler.
            while index<n and len(active)<workers:
                submit(0,index,build)
                index+=1
            if overlap or compiled==n:
                while ready and len(active)<workers and not failed_build:
                    submit(1,heappop(ready),inspect)
            if not active:
                break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                phase,i=active.pop(future)
                if phase==0:compiled+=1
                error=future.exception()
                if error is not None:
                    problems[phase,i]=error
                    if phase==0:failed_build=True
                elif phase==0:
                    if i!=0:heappush(ready,i)
                else:
                    results[i]=future.result()
    if problems:
        raise problems[min(problems)]
    return [results[i] for i in range(1,n)],sorted(events)
