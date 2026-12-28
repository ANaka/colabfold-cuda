from concurrent.futures import ThreadPoolExecutor
import functools, re, subprocess as sp

def capture(args):
    return sp.check_output(args, stderr=sp.STDOUT, text=True, errors="replace")

def require(cond, why):
    if not cond:
        raise ValueError(why)

def resource_values(line):
    # The last colon separates the decimal value. Keep extra fields in dump order.
    fields = line.split()
    values = {}
    for field in fields:
        key, _, value = field.rpartition(":")
        if key and value.isdecimal():
            values[key] = value
    keys = ("REG", "STACK", "SHARED", "LOCAL", "CONSTANT[0]")
    require(
        len(values) == len(fields) and all(k in values for k in keys),
        "Incomplete or ambiguous cuobjdump resource row: " + line[:240],
    )
    # Put the ABI and resource fields first, even if CONSTANT[2] precedes CONSTANT[0].
    fixed = tuple(int(values.pop(k)) for k in keys)
    return fixed + tuple(map(int, values.values()))

def resource_table(path):
    text = capture(["cuobjdump", "-res-usage", str(path)])
    rows = re.findall(r"Function ([^:\s]+):\s+([^\n]+)", text)
    parse = resource_values
    # Shorter objects can also repeat resource rows. Skip tiny or all-distinct samples.
    capacity = 1024
    sample = min(len(rows), capacity)
    if sample >= 32 and len({v for _, v in rows[:sample]}) < sample:
        parse = functools.lru_cache(maxsize=capacity)(parse)
    return {k: parse(v) for k, v in rows}

def inspect_linked(exe, objects, expected, bound, jobs=1):
    def symbol_counts():
        symbols = capture(["cuobjdump", "-symbols", str(exe)])
        counts = dict.fromkeys(("qb_ptr", "LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"), 0)
        for line in symbols.splitlines():
            if "STT_OBJECT" in line:
                for name in counts:
                    counts[name] += name in line
        return counts

    # Read both reports before the object pool. Delay symbol errors until after
    # object validation and keep only the four counts from a successful read.
    pending_symbols = None
    if jobs and jobs > 1:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending_symbols = pool.submit(symbol_counts)
            rows = resource_table(exe)
    else:
        rows = resource_table(exe)
    found = {}

    def check(table):
        for k, res in table.items():
            if k.startswith("_Z") and any(n in k for n in expected):
                require(k not in found, "Duplicate active kernel " + k)
                require(rows.get(k) == res, "Linked kernel missing or changed: " + k)
                found[k] = res

    # A completed future can hold a large table. Bound all outstanding results,
    # not just active processes, and validate in the original object order.
    workers = min(jobs or 1, 4)
    if workers <= 1 or not isinstance(objects, (list, tuple)) or len(objects) < 2:
        for path in objects:
            check(resource_table(path))
    else:
        pending = []
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            for path in objects:
                if len(pending) == workers:
                    check(pending.pop(0).result())
                if any(f.done() and f.exception() is not None for f in pending):
                    break  # Surface the failure in order below. Do not refill.
                pending.append(pool.submit(resource_table, path))
            while pending:
                check(pending.pop(0).result())
        finally:
            pending.clear()
            pool.shutdown(wait=True, cancel_futures=True)
    require(len(found) == sum(expected.values()), "Wrong linked kernel count")
    counts = pending_symbols.result() if pending_symbols is not None else symbol_counts()
    count = counts.pop("qb_ptr")
    require(count == bound, f"Expected {bound} flag pointer tables, saw {count}")
    for flag, hits in counts.items():
        require(hits == 1, f"{flag} must have one definition, found {hits}")
    log(f"Checked {len(found)} linked kernels and a single definition of each overflow flag")
