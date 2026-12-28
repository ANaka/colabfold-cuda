"""A deliberately concurrent memory stress test on synthetic compiler reports."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gc
import json
import runpy
import sys
import threading
import tracemalloc


def peak(helper, overlap, linked_mb, symbol_mb):
    start = threading.Barrier(2, timeout=10)
    complete = threading.Event()
    # Preallocate the inputs outside the trace. Each capture decodes a new string.
    row = b'Function _Zadd: REG:4 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:0\n'
    linked = b'# metadata'.ljust(127) + b'\n'
    linked = linked * (8192 * linked_mb) + row
    symbols = b'STT_FUNC _Zadd'.ljust(127) + b'\n'
    symbols = symbols * (8192 * symbol_mb)
    for name in (b'qb_ptr', b'LF_FL_PVOVF', b'TOK_S192_OVF_MASK', b'TOK_S192_OVF_MAX'):
        symbols += b'STT_OBJECT ' + name + b'\n'

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, fn, *args):
            ticket = super().submit(fn, *args)
            ticket.add_done_callback(lambda _: complete.set())
            return ticket

    live = []
    def capture(args):
        if args[-1] == 'obj':
            live.append(tracemalloc.get_traced_memory()[0])
            return row.decode()
        is_symbols = args[1] == '-symbols'
        text = (symbols if is_symbols else linked).decode()
        if overlap:
            # Hold the entire linked report until symbol counting finishes.
            start.wait()
            if not is_symbols and not complete.wait(10):
                raise RuntimeError('Symbol worker did not finish')
        return text

    fn = runpy.run_path(str(helper))['inspect_linked']
    logs = []
    fn.__globals__.update(capture=capture, log=logs.append, ThreadPoolExecutor=ObservedPool)
    gc.collect()
    tracemalloc.start()
    try:
        fn('image', ['obj'], {'add': 1}, 1, jobs=2)
        assert len(logs) == len(live) == 1
        return [tracemalloc.get_traced_memory()[1], live[0]]
    finally:
        tracemalloc.stop()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    folder = Path(sys.argv[1])
    print(json.dumps(['Python', sys.version.split()[0], 'peak and first-object live bytes']))
    for sizes in [(0, 8), (8, 8), (32, 8)]:
        results = [peak(folder / (name + '.py'), name == 'B', *sizes) for name in 'AB']
        print(json.dumps([*sizes, *results]))
