"""Exact host function comparison for the AArch64 ELF64 RELA toy fixture."""
from struct import Struct

HEADER = Struct('<16sHHIQQQIHHHHHH')
SECTION = Struct('<IIQQQQIIQQ')
SYMBOL = Struct('<IBBHQQ')
RELA = Struct('<QQq')


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def _view(raw, name):
    require(isinstance(raw, bytes) and len(raw) >= HEADER.size, 'missing ELF64 header')
    ident, kind, arch, version, _, _, shoff, _, eh, _, phnum, sh, count, names = HEADER.unpack_from(raw)
    require(ident[:7]==b'\x7fELF\x02\x01\x01' and (kind,arch,version)==(1,183,1),
            'expected little-endian AArch64 ET_REL')
    require(eh==HEADER.size and not phnum and sh==SECTION.size and 0<names<count<0xff00,
            'unsupported ELF header or extended index')

    def chunk(offset, size):
        require(offset>=eh and 0<size<=len(raw)-offset, 'invalid file range')
        return raw[offset:offset+size]

    sections = list(SECTION.iter_unpack(chunk(shoff, count*sh)))

    def data(idx, typ):
        require(0<idx<count and sections[idx][1]==typ and not sections[idx][2]&0x800,
                'wrong section type, index or compression')
        return chunk(*sections[idx][4:6])

    def cstr(table, offset):
        end = table.find(b'\0',offset)
        require(end>=0, 'invalid string reference')
        return table[offset:end]

    shstr=data(names,3)
    tabs=[i for i,s in enumerate(sections) if s[1]==2]
    require(len(tabs)==1 and sections[tabs[0]][9]==SYMBOL.size, 'need one ELF64 symbol table')
    tab=tabs[0]
    strings=data(sections[tab][6],3)
    symbytes=data(tab,2)
    require(len(symbytes)%SYMBOL.size==0, "truncated symbol table")
    symbols=list(SYMBOL.iter_unpack(symbytes))
    matches=[s for s in symbols if cstr(strings,s[0])==name]
    require(len(matches)==1 and matches[0][1]==0x12, 'need one global function')
    _,_,_,idx,start,size=matches[0]
    text=data(idx,1)
    require(sections[idx][2]&4 and start%4==size%4==0 and 0<size<=len(text)-start,
            'invalid executable range')

    def target(index):
        require(0<index<len(symbols), 'invalid relocation symbol')
        off,info,other,owner,_,_=symbols[index]
        require(owner<count or owner in (0xfff1,0xfff2), 'unsupported symbol section')
        label=cstr(strings,off)
        if info&15==3:  # STT_SECTION generally has an empty st_name.
            require(0<owner<count, 'missing target section')
            label=cstr(shstr,sections[owner][0])
        require(label, 'unnamed relocation target')
        return info,other,label

    refs=[]
    for n,section in enumerate(sections):
        if section[1] not in (4,9,19):
            continue
        require(0<section[7]<count, 'invalid relocation owner')
        if section[7]!=idx:
            continue
        require(section[1]==4 and section[6]==tab and section[9]==RELA.size and section[5]%RELA.size==0,
                'expected RELA linked to the symbol table')
        for offset,info,addend in RELA.iter_unpack(data(n,4)):
            require(offset<len(text), 'invalid relocation offset')
            if start<=offset<start+size:
                refs.append((offset-start,info&0xffffffff,addend,target(info>>32)))
    return text[start:start+size], sorted(refs)


def compare(left: bytes, right: bytes, name: str='toy_launch') -> bool:
    """Compare exact function bytes and named relocation records, ignoring ELF numbering."""
    require(isinstance(name,str) and name and '\0' not in name, 'empty or invalid symbol')
    key=name.encode('ascii')
    return _view(left,key)==_view(right,key)
