"""Reconstruct the expected assignment inputs and exact 24-way layout without c++filt or test code."""
import hashlib,json,zlib
D=lambda b:hashlib.sha256(b).hexdigest()
specs={'full': (11585, 0, 1), 'typed': (11585, 0, 64), 'equal': (11585, 17, 64), 'refs': (11585, 17, 64), 'near': (11585, 17, 129), 'churn': (11585, 17, 257), 'unique': (11585, 17, 11585), 'integer': (11585, 17, 1), 'small': (512, 17, 1)}
def make(case,n,t,period):
    signatures=[]
    for i in range(n):
        tp='Value%05d'%(i%period)
        if period==1:
            arg='int'
            rendered='int'
            suffix='i'
        else:
            arg='const %s, const int *, unsigned long, double'%tp
            rendered='const __grid_constant__ %s, int const*, unsigned long, double'%tp
            suffix='10%sPKimd'%tp
        name='_Z10arithmeticILi%dEEv%s'%(i,suffix)
        call='((void ( *)(%s))fn%s)'%(arg,name)
        owner=0 if i%8==0 else 1+zlib.crc32(name.encode())%24
        text='extern template __global__ void arithmetic<%d>(%s);\n'%(i,rendered)
        proto=arg
        if case in ('refs','near','churn','unique'):
            proto=arg.replace(',', ' &,' , 1)
        signatures.append((name,proto,call,owner,text))
    stub=''.join('void __device_stub_%s(%s);\n'%(s,a) for s,a,*_ in signatures)
    stub+=''.join('void __device_stub_%s(%s){__cudaLaunch(((char *)%s));}\n'%(s,a,c) for s,a,c,*_ in signatures[::-1])
    stub+=''.join('__cudaRegisterEntry(handle, %s, %s, 1);\n'%(c,s) for s,a,c,*_ in signatures[:n-t])
    if t:stub+='__cudaRegisterEntry(handle, '
    size=0
    whole=hashlib.sha256()
    ordered=sorted(signatures,key=lambda r:r[-1])
    for j in range(25):
        decl=b''.join(row[-1].encode() for row in ordered if row[-2]!=j)
        owners=[row[0] for row in ordered if row[-2]==j]
        assert owners
        syms=('\n'.join(owners)+'\n').encode()
        size+=len(decl)+len(syms)
        whole.update(decl+syms)
        if j:
            ident=D('\n'.join(sorted(owners)).encode())
            whole.update(('#functions %d\n#owners-sha256 %s\n'%(len(owners),ident)).encode())
    return [n,t,D(stub.encode()),size,whole.hexdigest()]
if __name__=='__main__':print(json.dumps({k:make(k,*v) for k,v in specs.items()},indent=2))
