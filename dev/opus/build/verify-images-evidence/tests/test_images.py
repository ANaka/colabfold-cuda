"""Isolate instructions() and use synthetic byte labels and fake filesystem/capture interfaces."""
import ast
from contextlib import contextmanager
from pathlib import Path as RealPath, PurePosixPath
from types import SimpleNamespace
from subprocess import CalledProcessError
import hashlib, re, sys, unittest

HERE=RealPath(__file__).resolve().parent
def helper(path):
    src=RealPath(path).read_text()
    fn,=[node for node in ast.walk(ast.parse(src)) if isinstance(node,ast.FunctionDef)
         and node.name=='instructions' and node.args.args[0].arg=='root']
    return ast.get_source_segment(src,fn)+'\n'
def code(src):
    fn=ast.parse(src).body[0]
    return compile(ast.Module([fn],type_ignores=[]),'<instructions only>','exec')

def word(n):return f'/* 0x{n:016x} */'
def function(name,value):
    return '  Function : '+name+'\n'+word(value)+' '+word(value+1)+'\n'
def image(label,name,n=0):
    return (label.encode('ascii'),function(name,n))

class World:
    """This mock never invokes a subprocess or creates an image file."""
    def __init__(self):
        w=self
        class Path(PurePosixPath):
            def iterdir(p):
                assert p in w.open_dirs
                return iter([k for k in w.files if k.parent==p])
            def read_bytes(p):
                assert p.parent in w.open_dirs
                w.calls.append(('read',p.name))
                if w.fail==('read',p.name):raise OSError(5,'mock read failure')
                return w.files[p][0]
            def absolute(p):return w.cwd/p
            def resolve(p):return w.cwd/p
        self.Path=Path
        self.cwd=Path('/mock')
        self.tmp=Path('/mock/temp')
        self.hosts={}; self.files={}; self.calls=[]
        self.open_dirs=set(); self.known={}; self.fail=None
        self.n=0
    @contextmanager
    def TemporaryDirectory(self,dir):
        assert dir==self.tmp
        self.n+=1
        path=dir/('scratch%04d'%self.n)
        self.open_dirs.add(path)
        try:yield str(path)
        finally:
            self.files={k:v for k,v in self.files.items() if k.parent!=path}
            self.open_dirs.remove(path)
    def register(self,root,images):
        self.hosts[self.cwd/root/'cf-af3-sp']=images
        for key,(ident,listing) in images:
            # Equal bytes have equal function listing data in this synthetic model.
            assert self.known.setdefault(ident,listing)==listing
    def check_output(self,argv,*,text=False,cwd=None):
        assert argv[0]=='cuobjdump' and argv[1] in ('-xelf','-sass')
        path=(self.Path(cwd) if cwd else self.cwd)/argv[-1]
        if argv[1]=='-xelf':
            assert argv[2]=='all' and self.Path(cwd) in self.open_dirs and not text
            self.calls.append(('extract',str(path)))
            if path not in self.hosts:raise FileNotFoundError(str(path))
            for name,data in self.hosts[path]:
                out=self.Path(cwd)/name
                assert out not in self.files
                self.files[out]=data
            if self.fail=='extract':raise CalledProcessError(7,argv)
            return b''
        assert text and cwd is None
        if path in self.hosts:
            self.calls.append(('host',path.name))
            return '\n'.join(v[1] for _,v in self.hosts[path])
        assert path.parent in self.open_dirs
        self.calls.append(('sass',path.name))
        if self.fail==('sass',path.name):raise CalledProcessError(8,argv)
        return self.files[path][1]
    def build(self,source):
        scope=dict(re=re,sp=self,tempfile=self,Path=self.Path,tmp=self.tmp,listings={})
        exec(code(source),scope)
        return scope['instructions'],scope['listings']
    def count(self,op):return sum(t==op for t,_ in self.calls)

def outcome(fn,*args):
    try:
        d=fn(*args)
        return 'ok',list(d.items())
    except (ValueError,RuntimeError,IndexError,FileNotFoundError) as e:
        return type(e).__name__,str(e),e.args
oldsrc=helper(HERE/'original.txt')
newsrc=helper(HERE/'candidate.txt')

class Images(unittest.TestCase):
    def setUp(self):
        self.w=w=World()
        self.root=w.Path('/mock/one')
        self.old,_=w.build(oldsrc)
        self.new,self.cache=w.build(newsrc)
    def tearDown(self):
        self.assertFalse(self.w.open_dirs)
        self.assertFalse(self.w.files)
    def compare(self,entries,count):
        self.w.register(self.root,entries)
        old=outcome(self.old,self.root,count)
        self.assertEqual(outcome(self.new,self.root,count),old)
        self.assertFalse(self.w.open_dirs or self.w.files)
        return old
    def test_reuse_replacement_reversion(self):
        first=image('first','Synthetic',10)
        same=[('case.1.test',first)]
        self.compare(same,1)
        self.root=self.w.Path('/mock/other')
        self.compare([('renamed.1.test',first)],1)
        self.assertEqual(self.w.count('sass'),1)
        changed=image('second','Synthetic',51)
        self.compare([('renamed.1.test',changed)],1)
        self.compare(same,1)
        self.assertEqual(self.w.count('sass'),2)
        self.assertEqual(self.w.count('extract'),4)
        self.assertEqual(self.w.count('read'),4)
        self.assertEqual(set(self.cache),{b'first',b'second'})
    def test_relative_root(self):
        self.root=self.w.Path('nested')
        self.assertEqual(self.compare([('renamed',image('root','X'))],1)[0],'ok')
    def test_count_and_return_isolation(self):
        imgs=[('example',image('x','a'))]
        self.compare(imgs,1)
        result=self.new(self.root,1)
        result.clear()
        self.assertIn('a',self.new(self.root,1))
        for n in [0,12,2,1]:
            self.compare(imgs,n)
        self.assertEqual(self.w.count('sass'),1)
        self.w.register(self.root,[('many',(b'many',''.join(function('X%d'%i,i) for i in range(12))))])
        self.assertEqual(self.new(self.root),self.old(self.root))
    def test_duplicate_names(self):
        x=image('x','X')
        for other in [x,image('y','X',2)]:
            bad=self.compare([('a',x),('b',other)],2)
            self.assertEqual(bad[:2],('RuntimeError','Bad instruction sequence for X'))
        self.assertEqual(self.w.count('sass'),2)
        self.assertEqual(self.compare([('d',(b'dup',2*x[1]))],2)[0],'RuntimeError')
    def test_empty_images(self):
        for n in (0,1,12):
            for files in [[],[('zero',(b'',''))],[('two',(b'other','no functions'))]]:
                out=self.compare(files,n)
                self.assertEqual(out[0],'ok' if n==0 else 'RuntimeError')
        self.assertEqual(self.w.count('sass'),2)
        self.compare([('empty',(b'','')),('x',image('xyz','X'))],1)
    def test_malformed_words_and_headers(self):
        for i,body in enumerate(['',word(8),word(1)*3,'/* 0x000000000000ABCD */',
                       '/* 0xdead */','/* 0xBAD */ '+word(3)+word(4)]):
            text='Function : Bad\n'+body
            files=[('file',(('bad%d'%i).encode(),text))]
            for _ in range(2):
                out=self.compare(files,1)
                self.assertEqual(out[0],'ok' if i==5 else 'RuntimeError')
        self.assertEqual(self.compare([('f',(b'header','Function : '))],0)[0],'IndexError')
    def test_no_cache_across_fixtures(self):
        self.compare([('f',image('abc','abcd'))],1)
        fresh,cache=self.w.build(newsrc)
        self.assertEqual(cache,{})
        self.assertEqual(fresh(self.root,1),self.new(self.root,1))
        self.assertEqual(self.w.count('sass'),2)
    def test_extraction_failure_even_on_hit(self):
        self.compare([('f',image('abc','abcd'))],1)
        self.w.fail='extract'
        with self.assertRaises(CalledProcessError) as e:self.new(self.root,1)
        self.assertEqual(e.exception.returncode,7)
        self.assertEqual(self.w.count('sass'),1)
    def test_read_and_dump_failures_cleanup_retry(self):
        files=[('a',image('abc','X')),('b',image('xyz','Y'))]
        self.w.register(self.root,files)
        for tag,error in [('read',OSError),('sass',CalledProcessError)]:
            self.w.fail=(tag,'b')
            with self.assertRaises(error):self.new(self.root,2)
            self.assertFalse(self.w.files or self.w.open_dirs)
            self.assertEqual(set(self.cache),{b'abc'})
        self.w.fail=None
        self.compare(files,2)
        self.assertEqual(self.w.count('sass'),3)
    def test_empty_bytes_dump_failure(self):
        self.w.register(self.root,[('empty',(b'',''))])
        self.w.fail=('sass','empty')
        with self.assertRaises(CalledProcessError):self.new(self.root,0)
        self.assertNotIn(b'',self.cache)
if __name__=='__main__':unittest.main()
