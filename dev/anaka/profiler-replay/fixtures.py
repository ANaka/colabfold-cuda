"""Create synthetic input databases in the current directory, without running a profiler."""
from pathlib import Path
import sqlite3

FILES = ("400000", "150000", "contiguous", "equal", "late")


def endpoints(key, i, count):
    origin = 520_000_000_000
    if key.isdecimal():
        quarter = i // (count // 4)
        start = origin + 2600*(i//2) + 12_000_000*quarter**2
        duration = 21_000 if i % 97 == 0 else 200 + 151*i % 3400
        return start, start + duration

    block, slot = divmod(i, 4)
    phase = block % 16
    base = origin + 8000*block
    if key != "contiguous":
        base += 30_000*(block//8)
    if key == "late" and block >= 99_968:
        base += 12_000_000
    start = base + (0, 0, 1300, 6250)[slot]
    duration = (900+11*phase, 8000, 2100+37*phase, 500+13*phase)[slot]
    return start, start + duration


def populate(db, key):
    size, names = (150_000, 150_000) if key == "150000" else (400_000, 64)
    # Preserve the original two schema formats. SQLite stores the creation text.
    sep = " " if key.isdecimal() else "\n          "
    db.execute("create table StringIds(id integer primary key, value text)")
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL(start integer, end integer, shortName integer,"
               + sep + "gridX integer, gridY integer, gridZ integer, deviceId integer, globalPid integer)")
    with db:
        db.executemany("INSERT INTO StringIds VALUES (?,?)",
                       ((i, f"example_operation_{i:06d}_variant") for i in range(names)))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?)",
                       ((*endpoints(key, i, size), 37*i % names, 128 + 19*i % 2048,
                         1 + i % 4, 1, 0, 2**53 + 5) for i in range(size)))


if __name__ == "__main__":
    for key in FILES:
        filename = Path(f"input-{key}.sqlite")
        filename.touch(exist_ok=False)
        connection = sqlite3.connect(filename)
        try:
            populate(connection, key)
        finally:
            connection.close()
        print(filename)
