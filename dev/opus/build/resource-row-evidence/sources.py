"""Verify the isolated checkers against the two versions of warp-quick.py without running either."""
import ast
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
functions = ['capture', 'require', 'resource_values', 'resource_table', 'inspect_linked']

def extract(path):
    text = Path(path).read_text()
    tree = ast.parse(text)
    return {node.name: ast.get_source_segment(text, node) for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in functions}

def verify(parent, changed):
    a, q = extract(parent), extract(changed)
    assert set(a) == set(q) == set(functions)
    assert {k for k in a if a[k] != q[k]} == {'resource_values', 'resource_table'}
    for variant, edited in [('A', set()), ('C', {'resource_table'}), ('E', {'resource_values'}),
                            ('Q', {'resource_values', 'resource_table'})]:
        selected = [(q if name in edited else a)[name] for name in functions]
        isolated = 'import functools, re, subprocess as sp\n\n' + '\n\n'.join(selected) + '\n'
        assert isolated == (here / (variant + '.py')).read_text(), variant
        print(variant, 'matched')

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    verify(*sys.argv[1:])
