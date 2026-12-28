from pathlib import Path

import re


def sample(pid):
    # Only processes started by this test. Follow each thread's children once.
    todo=[str(pid)]
    seen=set()
    rss=pss=procs=unavailable=0
    commands=[]
    while todo:
        pid=todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        place=Path('/proc')/pid
        try:
            exe=(place/'comm').read_text().strip()
            for thread in (place/'task').iterdir():
                try:
                    todo.extend((thread/'children').read_text().split())
                except (FileNotFoundError,ProcessLookupError):
                    pass
            data=(place/'smaps_rollup').read_text()
            metrics=dict(re.findall(r'^(Rss|Pss):\s+([0-9]+) kB',data,re.M))
            if set(metrics)!={'Rss','Pss'}:
                continue
            rss+=int(metrics['Rss'])
            pss+=int(metrics['Pss'])
            procs+=1
            commands.append(exe)
        except PermissionError:
            unavailable+=1
        except (FileNotFoundError,ProcessLookupError):
            continue
    return [rss,pss,procs,unavailable,sorted(commands)]
