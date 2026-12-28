"""Stand-alone report regression checks on inert synthetic text. No subprocesses."""
from pathlib import Path
import collections,hashlib,itertools,json,platform,random,runpy,sys
if not __debug__:raise RuntimeError('Keep assertions enabled')
def arm(name):
    fn=runpy.run_path(str(Path(__file__).with_name(name+'.py')))['resource_table']
    ctx=fn.__globals__
    ctx['capture']=lambda cmd:ctx['data']
    return ctx
a,b,c,cache_candidate=[arm(name) for name in 'AEQC']
def report(n,u):
    rows=[]
    for i in range(n):
        j=i%u if u else i
        rows.append(f'Function _Z13ArithmeticAddILi{i}EEvPf:\n  {row} EXTRA:{j}')
    return '\n'.join(rows)
def check_caches():
    for candidate in [c,cache_candidate]:
        parse=candidate['resource_values']
        calls=[]
        def tracked(text):
            calls.append(text)
            return parse(text)
        candidate['resource_values']=tracked
        for n,u,want in [(1,1,1),(31,1,31),(32,1,1),(32,16,16),(32,32,32),(33,33,33),
                         (64,4,4),(192,24,24),(512,64,64),(1023,1022,1022),(1024,17,17),
                         (1025,1024,1025),(1277,1023,1023)]:
            text=report(n,u)
            for t in [text,text,text.replace('REG:32','REG:40'),text]:
                calls.clear()
                a['data']=candidate['data']=t
                baseline=a['resource_table']('mock.o')
                assert list(candidate['resource_table']('mock.o').items())==list(baseline.items())
                assert len(calls)==want,(n,u,want,len(calls))
                counts['cache calls']+=1
        candidate['resource_values']=parse

def value(fn,*args):
    try: return ('tuple',fn(*args))
    except Exception as exc:return (type(exc).__name__,str(exc),exc.args)
counts=collections.Counter()
def compare(row):
    u,v=(value(ns['resource_values'],row) for ns in (a,b))
    assert u==v,(row[:200],u,v)
    counts['row '+u[0]]+=1
def table(text):
    for ns in a,b,c,cache_candidate:ns['data']=text
    x,y,z,w=[value(ns['resource_table'],'synthetic.o') for ns in (a,b,c,cache_candidate)]
    assert x==y==z==w,(x,y,z)
    if x[0]=='tuple':assert list(x[1])==list(y[1])==list(z[1])==list(w[1])
    counts['table '+x[0]]+=1
row='REG:32 STACK:0 SHARED:16384 LOCAL:0 CONSTANT[2]:8 CONSTANT[0]:1024'
assert b['resource_values'](row)==(32,0,16384,0,1024,8)
parts=row.split()
for case in itertools.permutations(parts+['TEXTURE:71']):compare(' '.join(case))
for sep in [chr(i) for i in range(0x110000) if chr(i).isspace()]:
    compare(sep+sep.join(parts)+sep)
    compare('  '+sep.join(parts)+sep+'KEY:5')
for i in range(len(row)+1):
    for token in (':','0',':7',' ',chr(0),'\n','\u20ac','-','\uff10','\U0001d7d9','\x85','\ud800'):
        compare(row[:i]+token+row[i:])
        compare(row[:i]+token+row[i+1:])
names=['REG','STACK','SHARED','LOCAL','CONSTANT[0]','CONSTANT[2]','TEXTURE','A:2',':','', 'reg', 'Reg', 'a::','A:2:1','@','\x00','\U0001f600']
nums=['','0','0012','0000','+0','-1','1_2','0xff','11.3','0:1','²','Ⅳ','١٢','１２','٣5','\U0001d7d9','١:٣:42','\u20101','١\u0300']
for key,num in itertools.product(names,nums):
    token=key+':'+num
    compare(row+' '+token); compare(token+' '+row); compare(' '.join([token,*parts[1:]]))
r=random.Random(6172231)
for _ in range(7000):
    sample=parts[:]
    for i in range(r.randrange(1,6)):sample.append(r.choice(names)+r.choice((':',':',':','::',''))+r.choice(nums))
    r.shuffle(sample)
    compare(r.choice([' ','\t','\r','\n','\x00','  ']).join(sample))
for extra in ('EXTRA:'+('3'*5000),'REG:'+('9'*5000),'x:'+('０'*5000)):
    compare(row+' '+extra)
    compare(row+' '+extra+' INVALID')
    compare(row.replace('REG:32',extra))
# Preserve unusual but previously accepted syntax. Unknown fields retain input order.
assert a['resource_values'](row+' A:2:９ ::1')==b['resource_values'](row+' A:2:９ ::1')==(32,0,16384,0,1024,8,9,1)
for n,u in itertools.product((0,1,2,8,15,16,17,31,32,33,64,191,192,511,512,1023,1024,1025,1550),(0,1,8,1024)):
    d=report(n,u)
    table(d)
    if n>0:table(d+'\nFunction Other:\n'+row+' EXTRA:4 EXTRA:5\n')
for _ in range(250):
    records=[]
    for i in range(r.randrange(1,64)):
        name=r.choice(['_Z7Dummy',f'_ZData{i}','Duplicate','foo:bar','', 'X Y'])
        detail=r.choice([row,row+' EX:3',row+' BAD',row+' REG:1',row+' X:1:2', ''])
        records.append('Function '+name+':'+r.choice(['\n',' ','\t','\r\n'])+detail)
    table('\n'.join(records))
check_caches()
print(json.dumps({'python':platform.python_version(),'counts':counts},sort_keys=True))
