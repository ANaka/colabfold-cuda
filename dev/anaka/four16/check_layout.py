"""CPU address and dependency checks for the n=1000 four-map synthetic case."""
from collections import Counter
from graphlib import TopologicalSorter
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
N, D, T, W = 1000, 48, 16, 16*48
PAYLOAD, PLANE = 64*D*2, 8192
B, KV, Q = 4*4096, 3*PAYLOAD + 2*PLANE, 5*PLANE
KOFF = 2*B
QOFF = KOFF + 3*KV
BARS = QOFF + 2*Q


def source():
    """Fail if generated map, gate, or synchronization code differs from the audit."""
    raw = runpy.run_path(str(HERE/"gen.py"))["sources"]()["plane.cu"]
    base = runpy.run_path(str(HERE.parent/"qt16/gen.py"))["sources"]()["plane.cu"]
    prefix, kernel = raw.decode().split("struct LayQT16 {")
    original, old = base.decode().split("struct LayQT16 {")
    assert prefix == original
    kernel, host = kernel.split("} // namespace tk90\n")
    # Retain the exact baseline consumer schedule and producer barrier operations.
    def sequence(s):
        s = s.split("} // namespace tk90\n")[0]
        return re.findall(r"\b(?:advK|advCK|barWait|barExpect|barInit|barArrive)\([^;]+?\);", s)
    assert sequence(kernel) and sequence(kernel) == sequence(old)
    assert kernel.count("barrier.cta.sync 1, 640") == 2
    assert "CUtensorMap g2" not in kernel + host
    assert "tok90_QT16K(const __grid_constant__ Params p)" in kernel
    calls = re.findall(r"tma3(?:H)?\(.*?&p\.(\w+),",kernel)
    assert calls == ["mb","mq32","mq","mq32","mb","mq32","mg","mq"]
    for fragment in (
        "KV_SLOT = 3 * KV_B + 2 * PLANE128", "G_TX = 5 * KV_B",
        "initPlane = tid >> 8", "initRow = (tid >> 2) & 63", "initChunk = 6 ^ (initRow & 7)",
        "s * L::KV_SLOT + initOffset)[tid & 3] = 0x1c001c00u",
        "tma3(dst + 3 * KV_B, &p.mq, gate, 3 * Wd + h * D, (q2 + j) * BQ, pair)",
        "plane < 3 ? plane * KV_B : 3 * KV_B + (plane - 3) * L::PLANE128",
        "gatePitch = (wg & 1) ? 64 : D", "gateXor = (wg & 1) ? ((ql & 7) << 3) : 0",
        "Gs + ql * gatePitch + (e ^ gateXor)", "Gs + (ql + 8) * gatePitch + (e ^ gateXor)",
        "gatePlane(gateA, planeA)", "gatePlane(gateB, planeB)",
    ):
        assert fragment in kernel, fragment
    for fragment in (
        "cuuint64_t(bytes ? stride8 : pitch), tokens", "cuuint64_t(bytes ? heads : samples)",
        "step = bytes ? stride8 : pitch * sizeof(__half)", "strides[] = {step, tokens*step}",
        "map(p.mq32, 48, 64, alt ? 3 : 5, CU_TENSOR_MAP_SWIZZLE_128B)",
        "map(p.mg, 48, 64, alt ? 3 : 5, CU_TENSOR_MAP_SWIZZLE_NONE)",
        "map(p.mb, 64, alt ? 256 : 64, 1, CU_TENSOR_MAP_SWIZZLE_64B)",
        "map(params[1].mq, 48, 64, 2, CU_TENSOR_MAP_SWIZZLE_128B)",
        "cudaLaunchKernelEx(&cfg, tk90::tok90_QT16K, p)",
    ):
        assert fragment in host, fragment
    print("PASS paired control, barrier sequence and four maps, generated SHA256", sha256(raw).hexdigest())


def sw128(addr):
    # Apply the SW128 permutation to an absolute byte address.
    return addr ^ ((addr >> 3) & 0x70)


def addresses():
    assert (KV, Q, BARS, BARS + 13*8 + 1024) == (34816, 40960, 219136, 220264)
    assert all(k % 1024 == 0 for k in (B, KV, Q, KOFF, QOFF, 3*PAYLOAD))
    assert KOFF+3*KV == QOFF and QOFF+10*PLANE == BARS
    # Packed SW64: each 4096-byte panel repeats the same swizzle phase.
    for panel,row,col in product(range(8), range(64), range(4)):
        off = panel*4096 + row*64 + 16*col
        physical = panel*4096 + row*64 + 16*(col ^ ((row >> 1) & 3))
        assert physical == off ^ ((off >> 3) & 0x30) and physical < KOFF
    for slot in range(3):
        start = KOFF + slot*KV
        stop = start + KV
        # Prior K/V deposits, including out-of-map zero fill, skip ONES.
        kv = {sw128(start+p*PLANE+r*128+2*d)
              for p,r,d in product(range(3),range(64),range(D))}
        ones = set()
        for tid in range(768):
            p, r = tid >> 8, (tid >> 2) & 63
            off = start + p*PLANE + r*128 + 16*(6 ^ (r & 7)) + 4*(tid & 3)
            ones.update((off,off+2))
        assert ones == {sw128(start+p*PLANE+r*128+2*d)
                        for p,r,d in product(range(3),range(64),range(48,56))}
        assert len(kv)*2 == 3*PAYLOAD and len(ones)*2 == 3*64*16
        assert not kv & ones and max(kv | ones) < stop
        # Hardware-side TMA destinations for dense G3 and two SW128 G2 planes.
        image = {}
        for p,r,d in product(range(5),range(64),range(D)):
            if p < 3:
                addr = start + 2*((p*64+r)*D + d)
            else:
                addr = sw128(start + 3*PAYLOAD + (p-3)*PLANE + r*128 + 2*d)
            assert start <= addr <= stop-2 and addr not in image
            image[addr] = p,r,d
        assert len(image) == 15360 and stop <= QOFF
        # Every half2 load, including the lane's second row, must find its own tag.
        readers = set()
        for p,tid,et,delta in product(range(5),range(128),range(6),(0,8)):
            ql = 16*(tid//32) + (tid%32)//4
            e = 8*et + 2*(tid%4)
            shift = ((ql & 7) << 3) if p >= 3 else 0
            pitch = 64 if p >= 3 else D
            base = p*PAYLOAD if p < 3 else 3*PAYLOAD + (p-3)*PLANE
            addr = start + base + 2*((ql+delta)*pitch + (e ^ shift))
            assert addr % 4 == 0
            for j in (0,1):
                assert image[addr+2*j] == (p, ql+delta, e+j)
                readers.add(addr+2*j)
        assert readers == image.keys()
    print("PASS 15360 half addresses per gate in all three slots, K/V and ONES disjoint")


def routes():
    jobs = Counter()
    live = Counter()
    for block in range(128):
        head, side, base = block//8, block%2, 2*(block & 6)
        if head == 0:
            # B8 is physically pitched at 1024 keys even for the last round.
            live["B"] += min(256,N-base*64)*1024
            live["KV"] += 2*3*N*D*2
        for channel in (W+head*D,2*W+head*D):
            assert channel % 8 == 0 and channel + D <= 4*W
        # Producer stacks 3 and 2 sample boxes at successive query pairs.
        stack = {}
        for j in (0,1):
            for plane in range(5):
                triple = plane < 3
                z = 2*side + plane if triple else 3*side + plane-3
                q = base + 2*(side if triple else 1-side) + j
                stack[j,plane] = z,q
                assert 0 <= z < 5 and 0 <= q < T
                if head == 0:
                    live["QG"] += 2*min(64,N-q*64)*D*2
                for channel in (head*D, 3*W+head*D):
                    assert channel % 8 == 0 and channel + D <= 4*W
        # Independently reconstruct each consumer's sample and query from K/V and B4.
        for wg,second in product(range(5),(0,1)):
            j = int(wg >= 2) if second else (wg >> 1) & 1
            panel = 2*(side ^ (wg & 1)) + j
            local = side + second if wg < 4 else 2-2*side
            plane = 3+second if wg & 1 else local
            assert 0 <= local < 3 and (plane >= 3) == bool(wg & 1)
            sample,query = 2*side + local, base + panel
            assert stack[j,plane] == (sample,query)
            jobs[head,sample,query] += 1
    assert jobs == Counter(product(range(16), range(5), range(T)))
    assert sum(min(64,N-64*q)*D for _,_,q in jobs) == 3840000
    assert (N-15*64, 48-(N-15*64), 16*64-N) == (40,8,24)
    assert live["B"]+live["KV"] == 6656000 and live["QG"] == 960000
    print("PASS all 1280 jobs exactly once, matched Q/G/K/V and B4, 3840000 live outputs")


def barriers(prefetch):
    # Abstract warp ordering. Every event waits for all of its predecessors.
    dag = TopologicalSorter()
    order = (["B0"] if prefetch else []) + ["Q"]
    for t in range(T):
        order.append(f"K{t}")
        if t or not prefetch:
            order.append(f"B{t}")
        order.append(f"V{t}")
    order += ["G0","G1"]
    assert len(set(order)) == len(order) == 51
    # TMA arrivals count logical bytes despite swizzle holes and tail zero fill.
    payloads = {"Q":[3*PAYLOAD,2*PAYLOAD]*2,"K":[3*PAYLOAD],"V":[3*PAYLOAD],
                "B":[B],"G":[3*PAYLOAD,2*PAYLOAD]}
    assert sum(len(payloads[x[0]]) for x in order) == 56
    assert [sum(payloads[c]) for c in "QKVBG"] == [61440,18432,18432,16384,30720]
    for previous,current in zip(order,order[1:]):
        dag.add(current,previous)
    # K and V advance a common three-slot ring. G overwrites the next two
    # retired generations while V15 can still be in use in slot 1.
    ring = [x for x in order if x[0] in "KVG"]
    live = {}
    slot = phase = 0
    for i,name in enumerate(ring):
        assert (slot,phase) == (i%3,(i//3)&1)
        if i >= 3:
            old,old_phase = live[slot]
            assert old == ring[i-3] and old_phase == (phase ^ 1)
            dag.add(name,"empty"+old)
            if name[0] == "G":
                assert (slot,old,old_phase) == [(2,"V14",1),(0,"K15",0)][i-32]
        live[slot] = name,phase
        slot += 1
        if slot == 3:
            slot = 0
            phase ^= 1
    assert [live[i][0] for i in range(3)] == ["G1","V15","G0"]
    for t in range(2,T):
        assert (((t//2)&1)^1) == (((t-2)//2)&1)
        dag.add(f"B{t}",f"emptyB{t-2}")
    arrivals = Counter()
    for w in range(20):
        wg = w//4
        last = "Q"
        for t in range(T):
            def read(label, src):
                nonlocal last
                event = (w,t,label)
                dag.add(event,last,src)
                last = event

            def release(src):
                nonlocal last
                event = (w,t,"release"+src)
                dag.add(event,last)
                dag.add("empty"+src,event)
                last = event
                arrivals[src] += 1

            k,b,v = f"K{t}",f"B{t}",f"V{t}"
            read("k",k)
            read("b0",b)
            if t < T-1:
                if wg == 4:
                    read("b1",b)
                release(b)
                read("v",v)
            else:
                read("v",v)
                read("b1",b)
                release(b)
            release(k)
            release(v)
        dag.add("retireQ",last)
        for j in ({0,1} if wg == 4 else {wg//2}):
            dag.add((w,"output",j),"retireQ",f"G{j}")
    assert arrivals == Counter({x:20 for x in order if x[0] in "KVB"})
    steps = list(dag.static_order())
    assert len(steps) == 51 + 48 + 20*T*6 + 4*15 + 20 + 1 + 24
    print("PASS prefetch",int(prefetch),"acyclic warp dependencies, 20 releases per generation")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    source()
    addresses()
    routes()
    barriers(False)
    barriers(True)
