#!/usr/bin/env python3
"""Check SASS in kernels launched by one standalone Hopper forward call."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile

# Match arithmetic and conversions. Loading/storing an ordinary byte is allowed.
NARROW = re.compile(r'E4M3|E5M2|E8M0|(?:^|\.)(?:QGMMA|IGMMA|IMMA|IDP|DP4A|DP2A)(?:\.|$)')
OP = re.compile(r'\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([\w.]+)')


def output(command):
    # The CUDA ELF files can trigger benign symbol ordering and indirect
    # branch warnings. We only need the opcodes, never a control flow graph.
    result = sp.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{command[0]} failed: {result.stderr}')
    return result.stdout


def inspect(log):
    calls = {}
    for line in log.read_text().splitlines():
        count, name = line.split(maxsplit=1)
        calls[name] = int(count)
    if not calls:
        raise RuntimeError("no kernel activity")
    found, hits = set(), {}
    for module in log.parent.glob(log.name + '.*.cubin'):
        symbols = output(['readelf', '-Ws', module])
        indices = []
        for line in symbols.splitlines():
            fields = line.split()
            if len(fields) >= 8 and fields[3] == 'FUNC' and fields[-1] in calls:
                indices.append(fields[0].rstrip(':'))
        if not indices:
            continue
        code = output(['nvdisasm', '-c', '-ndf', '-fun', ','.join(indices), module])
        if 'EF_CUDA_SM90 ' not in code:
            raise RuntimeError(f'{module.name} is not a Hopper module')
        name = None
        for line in code.splitlines():
            if line.lstrip().startswith('.section'):
                section = re.match(r'\s*\.section\s+\.text\.([^,\s]+)', line)
                if section:
                    name = section[1]
            match = OP.match(line)
            if name in calls and match:
                found.add(name)
                opcode = match[1]
                if NARROW.search(opcode):
                    hits.setdefault(name, set()).add(opcode)
    for name in sorted(calls.keys() - found):
        print('unresolved', name)
    for name, ops in sorted(hits.items()):
        print('narrow', calls[name], name, *sorted(ops))
    print(f'{len(found)}/{len(calls)} kernels resolved, {sum(calls.values())} launches, '
          f'{len(hits)} kernels with narrow instructions, {sum(calls[k] for k in hits)} launches')
    if len(found) != len(calls):
        raise RuntimeError('incomplete kernel coverage')
    return bool(hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expect-narrow', action='store_true', help='require a positive control')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command or '--profile' in command:
        parser.error('pass a standalone command without --profile')
    for tool in ('g++', 'readelf', 'nvdisasm'):
        if not shutil.which(tool):
            parser.error(f'{tool} must be on PATH')
    cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))
    with tempfile.TemporaryDirectory() as work:
        trace = Path(work) / 'trace.so'
        log = Path(work) / 'kernels'
        sp.run(['g++', '-std=c++17', '-fPIC', '-shared', '-O2', Path(__file__).with_suffix('.cpp'),
                '-I' + str(cuda / 'include'), '-L' + str(cuda / 'lib64'),
                '-Wl,-rpath,' + str(cuda / 'lib64'), '-lcupti', '-o', trace], check=True)
        env = dict(os.environ, CUDA_INJECTION64_PATH=str(trace), LF_OPS_LOG=str(log))
        sp.run(command, env=env, check=True)
        if inspect(log) != args.expect_narrow:
            raise SystemExit('unexpected narrow instruction result')


if __name__ == '__main__':
    main()
