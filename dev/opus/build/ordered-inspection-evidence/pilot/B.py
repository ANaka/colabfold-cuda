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
    rows = resource_table(exe)
    found = {}

    def check(table):
        for k, res in table.items():
            if k.startswith("_Z") and any(n in k for n in expected):
                require(k not in found, "Duplicate active kernel " + k)
                require(rows.get(k) == res, "Linked kernel missing or changed: " + k)
                found[k] = res

    # Bound both the concurrent dumps and the number of tables waiting for validation.
    # map yields in input order, so a later object cannot win a diagnostic race.
    workers = min(jobs, 4, len(objects)) if isinstance(objects, (list, tuple)) else 1
    if workers < 2:
        for path in objects:
            check(resource_table(path))
    else:
        with ThreadPoolExecutor(workers) as pool:
            for i in range(0, len(objects), workers):
                for table in pool.map(resource_table, objects[i:i + workers]):
                    check(table)
                    del table
    require(len(found) == sum(expected.values()), "Wrong linked kernel count")
    symbols = capture(["cuobjdump", "-symbols", str(exe)])
    count = sum("STT_OBJECT" in x and "qb_ptr" in x for x in symbols.splitlines())
    require(count == bound, f"Expected {bound} flag pointer tables, saw {count}")
    for flag in ("LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"):
        hits = [x for x in symbols.splitlines() if "STT_OBJECT" in x and flag in x]
        require(len(hits) == 1, f"{flag} must have one definition, found {len(hits)}")
    log(f"Checked {len(found)} linked kernels and a single definition of each overflow flag")
