"""Report traced Python allocation deltas for two retained texts and one eviction."""
import gc
from pathlib import Path
import runpy
import sys
import tempfile
import tracemalloc

HERE = Path(__file__).resolve().parent
helpers = runpy.run_path(str(HERE/"test_cache.py"))
count = 11585
names = [f"_Z10arithmeticILi{i}EEvi" for i in range(count+1)]
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    paths = [Path(tmp)/key for key in ("old","current","third")]
    paths[0].write_text(helpers["text"](names[:-1], 17))
    paths[1].write_text(helpers["text"](names))
    paths[2].write_text(helpers["text"](names[:-1], 0))
    print(sys.version.split()[0], "input bytes", [p.stat().st_size for p in paths])
    for label, script in zip(("parent", "candidate"), sys.argv[1:], strict=True):
        env = helpers["load"](Path(script))
        parse = env["entries"]
        cache = env.get("_parse_entries")
        small = Path(tmp)/"small"
        small.write_text(helpers["text"](tail=1))
        parse(small)
        if cache:
            cache.cache_clear()
        gc.collect()
        tracemalloc.start()
        for p in (*paths[:2], *paths):
            # Release the caller's return value before measuring retained allocations.
            parse(p)
            gc.collect()
            retained, peak = tracemalloc.get_traced_memory()
            print(label, p.name, "retained_B", retained, "peak_B", peak,
                  "keys", cache.cache_info().currsize if cache else 0)
            tracemalloc.reset_peak()
        if cache:
            cache.cache_clear()
            gc.collect()
            print(label, "after clear retained_B", tracemalloc.get_traced_memory()[0])
        tracemalloc.stop()
