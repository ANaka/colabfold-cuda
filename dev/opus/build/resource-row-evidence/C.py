import functools, re, subprocess as sp

def capture(args):
    return sp.check_output(args, stderr=sp.STDOUT, text=True, errors="replace")

def require(cond, why):
    if not cond:
        raise ValueError(why)

def resource_values(line):
    # cuobjdump may print e.g. CONSTANT[2]:12 before CONSTANT[0]:1408.
    # Place the five fields used by the ABI / resource checks first, preserving
    # every other field for the object-to-executable consistency check.
    fields = re.findall(r"(\S+?):(\d+)(?=\s|$)", line)
    values = dict(fields)
    keys = ("REG", "STACK", "SHARED", "LOCAL", "CONSTANT[0]")
    require(
        len(fields) == len(values) == len(line.split()) and all(k in values for k in keys),
        "Incomplete or ambiguous cuobjdump resource row: " + line[:240],
    )
    return tuple(int(values[k]) for k in keys) + tuple(int(v) for k, v in fields if k not in keys)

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

def inspect_linked(exe, objects, expected, bound):
    rows = resource_table(exe)
    found = {}
    for path in objects:
        for k, res in resource_table(path).items():
            if k.startswith("_Z") and any(n in k for n in expected):
                require(k not in found, "Duplicate active kernel " + k)
                require(rows.get(k) == res, "Linked kernel missing or changed: " + k)
                found[k] = res
    require(len(found) == sum(expected.values()), "Wrong linked kernel count")
    symbols = capture(["cuobjdump", "-symbols", str(exe)])
    count = sum("STT_OBJECT" in x and "qb_ptr" in x for x in symbols.splitlines())
    require(count == bound, f"Expected {bound} flag pointer tables, saw {count}")
    for flag in ("LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"):
        hits = [x for x in symbols.splitlines() if "STT_OBJECT" in x and flag in x]
        require(len(hits) == 1, f"{flag} must have one definition, found {len(hits)}")
    log(f"Checked {len(found)} linked kernels and a single definition of each overflow flag")
