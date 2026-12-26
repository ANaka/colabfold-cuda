"""Emit the 24-process sequence. Each line is one fresh invocation of graph."""
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent
SOURCE = '07e20529cd9ff41ee295d65557390653bf986b6640f7d6d09c580169eac51772'
CELLS = (('one', 'immediate'), ('zero', 'after'), ('one', 'all'),
         ('one', 'after'), ('two', 'after'), ('one', 'hold'))
ARMS = ('steady', 'window')
FIRST = tuple((f, l, a) for i, (f, l) in enumerate(CELLS)
              for a in (ARMS[::-1] if i % 2 else ARMS))
CASES = FIRST + FIRST[::-1]


def digest(raw):
    return sha256(raw).hexdigest()


if __name__ == "__main__":
    for i, case in enumerate(CASES):
        print(f"{i:02d}", *case)
