"""Compile unsigned unit in place under two front-end contexts. No linking or execution."""
from pathlib import Path
import json, shutil, subprocess as sp, sys, tempfile

HERE=Path(__file__).resolve().parent
ANCHOR='// BLANK_ANCHOR\n'
NAMES=['base']+['space'+str(i) for i in range(1,13)]+['statement8','statement11','after8','line0','line1','line8','interior8','host8','arg8','literal8','repeat','host','literal','argument','hostblank8','ref1','ref2','refshift','split']

def cases(text):
    assert all(text.count(k)==1 for k in (ANCHOR,'73u','17u','41u','input + 17u;'))
    def blanks(source, count, reset=False):
        tail=f'#line {text.partition(ANCHOR)[0].count(chr(10))+2}\n' if reset else ''
        return source.replace(ANCHOR,ANCHOR+'\n'*count+tail)
    host=text.replace('73u','79u')
    lit=text.replace('17u','19u')
    arg=text.replace('41u','43u')
    line=text.replace('input + 17u;', 'input + 17u + __LINE__;')
    def add(source,n):
        return source.replace(ANCHOR, ''.join('static_assert(true);\n' for _ in range(n))+ANCHOR)
    other=text.replace('    return result;', '    volatile unsigned item1 = x + 11u;\n    volatile unsigned item2 = x + 13u;\n    return result ^ item1;')
    ref=other.replace('result ^ item1;', 'result ^ item2;')
    split=text.replace('input + 17u;', 'input +\n#ifdef SP_LIST\n19u;\n#else\n17u;\n#endif')
    rows=[text]+[blanks(text,i) for i in range(1,13)]+[add(text,8),add(text,11),
          text+'static_assert(true);\n'*8,line,blanks(line,1),blanks(line,8),
          text.replace("    unsigned &result", "\n"*8 + "    unsigned &result"),
          add(host,8),add(arg,8),add(lit,8),text,host,lit,arg,blanks(host,8),other,ref,add(ref,8),split]
    assert len(rows)==len(NAMES)
    return dict(zip(NAMES,rows))

def run(args, work):
    r=sp.run(args,cwd=work,capture_output=True,timeout=60)
    if r.returncode:
        print(r.stdout[-800:],r.stderr[-800:],flush=True)
        r.check_returncode()
    return r.stdout

def main(out):
    assert __debug__
    out.mkdir(mode=0o700,exist_ok=True)
    (out/'version.txt').write_bytes(run(['nvcc','--version'],out))
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        (work/'slice.cu').write_text('#include "unit.cu"\n#include SP_LIST\n')
        (work/'part.inc').write_text('')
        for name,src in cases((HERE/'toy.cu').read_text()).items():
            dst=out/name
            dst.mkdir()
            (dst/'unit.cu').write_text(src)
            (work/'unit.cu').write_text(src)
            for unit in ('unit','slice'):
                path=dst/unit
                path.mkdir()
                cmd=['nvcc','-O1','-std=c++17','-gencode','arch=compute_90a,code=sm_90a',
                     '--default-stream','per-thread','--use_fast_math','-static-global-template-stub=false',
                     '-diag-suppress','20279']
                if unit=='slice':cmd+=['-I.', '-DSP_LIST="part.inc"']
                cmd+=['--keep','--keep-dir','keep','-c',unit+'.cu','-o','unit.o']
                (path/'args.json').write_text(json.dumps(cmd)+'\n')
                with tempfile.TemporaryDirectory(dir=work) as ident:
                    Path(ident).rename(work/'keep')
                    run(cmd,work)
                    for ext in ('gpu','stub.c','cpp'):
                        shutil.copyfile(work/'keep'/(unit+'.cudafe1.'+ext),path/('kept.'+ext))
                    lines=(work/'keep'/(unit+'.cpp1.ii')).read_text().splitlines()
                    hits=[(i+1,x) for i,x in enumerate(lines) if 'unsigned toy_adjust(' in x or 'unsigned value = input' in x or 'result = value;' in x or 'unsigned &destination = ' in x]
                    (path/'positions.json').write_text(json.dumps(hits)+'\n')
                    (work/'keep').rename(ident)
                for key,opts in [('sass',['-sass']),('resource',['-res-usage']),('elf',['-lelf'])]:
                    (path/(key+'.txt')).write_bytes(run(['cuobjdump',*opts,'unit.o'],work))
                shutil.copyfile(work/'unit.o',path/'host.o')
                print(name,unit,'done',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
