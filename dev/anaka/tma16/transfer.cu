// CUDA 13, Linux. Build with nvcc -std=c++17 -O3 -arch=sm_90a transfer.cu -o transfer
// ./transfer          full verification only
// ./transfer --time   same verification, then eager transport diagnostics
// ./transfer --graph  same verification, then 16-node graph diagnostics
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "layout.hpp"

using namespace copy16;
using Word = uint16_t;
constexpr int Threads = 128, Guard = 2097152, SGuard = 512;
constexpr Word Red = 0xd35a, Empty = 0xdead, Unloaded = 0x7744;
constexpr int Reps=16, Warm=2;

static void fail(const char* what) {
    std::fprintf(stderr, "FAIL %s\n", what);
    std::exit(1);
}
#define CK(expr) do { auto rc_ = (expr); if (rc_ != cudaSuccess) { \
 std::fprintf(stderr,"FAIL line=%d %s %s\n", __LINE__, #expr, cudaGetErrorString(rc_)); std::exit(1); } } while (0)

struct Maps { CUtensorMap body, edge; };
struct Fault { unsigned count, location, got, expected, kind; };
struct Args {
    Shape s;
    int high, edge_only;
    Word* data;
    Word* witness;
    Fault* fault;
};

// Data are unsigned 16-bit words transported through BF16 or FP16 descriptors.
// The pair of low and high tags identifies every physical word in these cases.
__host__ __device__ static inline Word tag(int i, int high) {
    return Word(high ? 0x4400 + (i >> 14) : 0x0400 + (i & 0x3fff));
}
__host__ __device__ static inline Word stamp(int block, int word) {
    return tag(block * 137 + word, 0);
}
__host__ __device__ static inline int probe(int id, int group) {
    return (id*239 + group*41 + 13) & (Words-1);
}
__device__ static inline void check(Fault* f, int kind, int loc, Word got, Word expected) {
    if (got != expected && atomicAdd(&f->count, 1u) == 0) {
        f->kind=kind; f->location=loc; f->got=got; f->expected=expected;
    }
}

// Reference given a physical shared word. Derive position and channel without
// using descriptor strides, origins or the command generator.
__host__ __device__ static inline int address(Shape s, int id, int g, int word) {
    int raw = word ^ (((word >> 6)&7) << 3);
    int r = (raw / 64) & 63;
    int c = 128*g + 64*(raw/4096) + raw%64;
    int cols = s.n/64, a, b;
    if (id < s.n*cols) { a=id/cols; b=(id%cols)*64+r; }
    else { a=(id-s.n*cols)*4 + r/16; b=cols*64 + r%16; }
    if (a >= s.n || b >= s.n) return -1;
    return ((s.transpose ? b*s.n+a : a*s.n+b)*s.channels + c);
}

// Initialize or audit every global word, both red zones and the unused quarter.
// A timed store uses a CTA pattern plus a distinct first word in each plane.
// Derive the expected tile and quarter independently from the global address.
template<bool Audit>
__global__ void image(Args a, bool store, bool timed, int blocks) {
    const Shape s=a.s;
    int i=int(blockIdx.x*blockDim.x + threadIdx.x) - Guard;
    if (i >= s.size()+Guard) return;
    Word expected = Red;
    if (i >= 0 && i < s.size()) {
        expected = store ? Empty : tag(i,a.high);
        if (Audit && store) {
            int c=i%s.channels, pos=i/s.channels;
            int row=s.transpose ? pos%s.n : pos/s.n;
            int col=s.transpose ? pos/s.n : pos%s.n;
            int cols=s.n/64;
            bool edge=col>=cols*64;
            if (c < 384 && (!a.edge_only || edge)) {
                if (!timed) expected=tag(i,a.high);
                else {
                    int id=edge ? s.n*cols + row/4 : row*cols + col/64;
                    int r=edge ? (row%4)*16 + col-cols*64 : col%64;
                    int word=((c%128)/64)*4096 + r*64 + (((c%64)/8)^(r%8))*8 + c%8;
                    expected=stamp(id%blocks,word);
                    if (r==0 && c%64==0)
                        expected=Word((c%128 ? 0x9000 : 0x5000) + 3*id + c/128);
                }
            }
        }
    }
    if constexpr (Audit) check(a.fault, 1, i+Guard, a.data[i], expected);
    else a.data[i]=expected;
}

__device__ __forceinline__ uint32_t smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void init(uint32_t b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "fence.mbarrier_init.release.cluster;\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void expect(uint32_t b) {
    asm volatile("{.reg .b64 s; mbarrier.arrive.expect_tx.shared::cta.b64 s,[%0],%1;}\n"
                 :: "r"(b), "r"(Bytes) : "memory");
}
__device__ __forceinline__ void wait_ready(uint32_t b, int phase) {
    uint32_t ok;
    do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
                     "selp.u32 %0,1,0,p;}\n" : "=r"(ok) : "r"(b), "r"(phase) : "memory");
    } while (!ok);
}
template<int Mode, bool Store>
struct Issue {
    const CUtensorMap* m;
    uint32_t base, bar;
    // A host arm is present solely so the shared host/device command template
    // can be instantiated by nvcc's host pass. It is never used by the driver.
    __host__ __device__ __forceinline__ void operator()(int off, int x, int y, int z, int u) {
#if defined(__CUDA_ARCH__)
        uint32_t p=base+off;
        if constexpr (Store && Mode == Join)
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0,{%2,%3,%4,%5}],[%1];\n"
                         :: "l"(m),"r"(p),"r"(x),"r"(y),"r"(z),"r"(u) : "memory");
        else if constexpr (Store)
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{%2,%3,%4}],[%1];\n"
                         :: "l"(m),"r"(p),"r"(x),"r"(y),"r"(z) : "memory");
        else if constexpr (Mode == Join)
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0],[%1,{%3,%4,%5,%6}],[%2];\n"
                         :: "r"(p),"l"(m),"r"(bar),"r"(x),"r"(y),"r"(z),"r"(u) : "memory");
        else
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0],[%1,{%3,%4,%5}],[%2];\n"
                         :: "r"(p),"l"(m),"r"(bar),"r"(x),"r"(y),"r"(z) : "memory");
#else
        std::abort();
#endif
    }
};

// A single elected issuer per CTA. The timed specialization touches one
// witness per load, or stamps both planes before each store.
// Inspect uses unique tags for every store and checks every shared load word.
template<int Mode, bool Store, bool Inspect>
__global__ void copy_kernel(const __grid_constant__ Maps maps, Args a) {
    __shared__ __align__(1024) Word area[Words+2*SGuard];
    __shared__ unsigned long long full;
    Word* data = area+SGuard;
    int tid=threadIdx.x, block=blockIdx.x;
    const uint32_t b=smem(&full);
    if (!Store && !tid) init(b);
    for (int i=tid; i<SGuard; i+=Threads) area[i]=data[Words+i]=Red;
    if (Store && !Inspect)
        for (int i=tid; i<Words; i+=Threads) data[i]=stamp(block,i);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const Shape s=a.s;
    int phase=0;
    if (Inspect || tid==0) {
        for (int id=block+(a.edge_only ? s.body() : 0); id<s.tiles(); id+=gridDim.x) {
            Tile t=tile(s,id);
            const CUtensorMap* map=t.edge ? &maps.edge : &maps.body;
            for (int g=0; g<s.groups(); ++g) {
                if constexpr (Inspect) {
                    for (int i=tid; i<Words; i+=Threads) {
                        int k=address(s,id,g,i);
                        data[i]=Store ? (k<0 ? Unloaded : tag(k,a.high)) : Unloaded;
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                }
                if (tid==0) {
                    if constexpr (!Store) expect(b);
                    if constexpr (Store && !Inspect) {
                        // The prior read-0 protects this overwrite. The two first
                        // rows are always in bounds, including the 8-live edge.
                        data[0]=Word(0x5000 + 3*id + g);
                        data[4096]=Word(0x9000 + 3*id + g);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                    Issue<Mode,Store> submit{map, smem(data), b};
                    commands<Mode>(s,t,g,submit);
                    if constexpr (Store) {
                        asm volatile("cp.async.bulk.commit_group;\n"
                                     "cp.async.bulk.wait_group.read 0;" ::: "memory");
                    } else {
                        wait_ready(b,phase);
                        phase^=1;
                        if constexpr (!Inspect) {
                            a.witness[3*id+g]=data[probe(id,g)];
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        }
                    }
                }
                if constexpr (Inspect) {
                    __syncthreads();
                    if constexpr (!Store) {
                        for (int i=tid; i<Words; i+=Threads) {
                            int k=address(s,id,g,i);
                            check(a.fault,2,(3*id+g)*Words+i,data[i],k<0 ? 0 : tag(k,a.high));
                        }
                    }
                    for (int i=tid; i<SGuard; i+=Threads) {
                        check(a.fault,3,i,area[i],Red);
                        check(a.fault,4,i,data[Words+i],Red);
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                }
            }
        }
        if (tid==0 && Store) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        if (tid==0 && !Store) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(b) : "memory");
    }
    __syncthreads();
    if constexpr (!Inspect) {
        for (int i=tid; i<SGuard; i+=Threads) {
            check(a.fault,3,i,area[i],Red);
            check(a.fault,4,i,data[Words+i],Red);
        }
    }
}

using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                     const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                     CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                     CUtensorMapFloatOOBfill);
static Maps make_maps(Encode encode, Shape s, Word* base, int mode) {
    Maps maps{};
    for (int edge=0; edge<2; ++edge) {
        const Box d=descriptor(s,mode,edge);
        cuuint64_t dims[4], pitches[3];
        cuuint32_t sizes[4], step[]={1,1,1,1};
        for (int i=0; i<4; ++i) { dims[i]=d.dims[i]; sizes[i]=d.box[i]; }
        for (int i=0; i<3; ++i) pitches[i]=d.stride[i];
        auto type=(s.channels==128 && !s.flat) ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
        auto rc=encode(edge ? &maps.edge : &maps.body, type, d.rank, base, dims, pitches, sizes, step,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc!=CUDA_SUCCESS) {
            std::fprintf(stderr, "FAIL encode rc=%d n=%d channels=%d swap=%d flat=%d mode=%d edge=%d\n",
                         int(rc),s.n,s.channels,s.transpose,s.flat,mode,edge);
            std::exit(1);
        }
    }
    return maps;
}

struct Test {
    int which;
    bool store;
    Args a;
    Maps maps[3];
    const char* dir() const { return store ? "store" : "load"; }
    bool relevant() const { return store || a.s.channels==128; }
};

template<bool Store, bool Inspect>
static void enqueue(const Test& t, int mode, int blocks, cudaStream_t stream) {
    if (mode==Row) copy_kernel<Row,Store,Inspect><<<blocks,Threads,0,stream>>>(t.maps[Row],t.a);
    else if (mode==Group) copy_kernel<Group,Store,Inspect><<<blocks,Threads,0,stream>>>(t.maps[Group],t.a);
    else copy_kernel<Join,Store,Inspect><<<blocks,Threads,0,stream>>>(t.maps[Join],t.a);
}
template<bool Inspect>
static void run(const Test& t, int mode, int blocks, cudaStream_t stream=nullptr) {
    if (t.store) enqueue<true,Inspect>(t,mode,blocks,stream);
    else enqueue<false,Inspect>(t,mode,blocks,stream);
}

static int image_blocks(const Test& t) { return (t.a.s.size()+2*Guard+255)/256; }
static void setup(const Test& t) {
    CK(cudaMemset(t.a.fault,0,sizeof(Fault)));
    if (!t.store) CK(cudaMemset(t.a.witness,0xff,t.a.s.tiles()*3*sizeof(Word)));
    image<false><<<image_blocks(t),256>>>(t.a,t.store,false,0);
    CK(cudaGetLastError());
}

static void audit(const Test& t, int mode, bool timed, int blocks) {
    CK(cudaGetLastError());
    image<true><<<image_blocks(t),256>>>(t.a,t.store,timed,blocks);
    CK(cudaGetLastError());
    Fault f{};
    CK(cudaMemcpy(&f,t.a.fault,sizeof f,cudaMemcpyDeviceToHost));
    if (f.count) {
        std::fprintf(stderr, "FAIL audit n=%d case=%s dir=%s high=%d edgeOnly=%d mode=%d timed=%d blocks=%d"
                     " count=%u kind=%u loc=%u got=%04x expected=%04x\n",
                     t.a.s.n,label(t.which),t.dir(),t.a.high,t.a.edge_only,mode,timed,blocks,
                     f.count,f.kind,f.location,f.got,f.expected);
        std::exit(1);
    }
    if (timed && !t.store) {
        Shape s=t.a.s;
        std::vector<Word> result(3*s.tiles());
        CK(cudaMemcpy(result.data(),t.a.witness,result.size()*sizeof(Word),cudaMemcpyDeviceToHost));
        for (int id=0;id<s.tiles();++id) for (int g=0;g<3;++g) {
            int i=address(s,id,g,probe(id,g));
            Word expected=(g>=s.groups()) ? 0xffff : i<0 ? 0 : tag(i,t.a.high);
            if (result[3*id+g]!=expected) fail("timing load witness");
        }
    }
}

static void verify(Test& t, int sms) {
    for (int mode=0; mode<3; ++mode) {
        for (int high=0; high<2; ++high) {
            t.a.high=high;
            // Edge-only stores make wrong wraparound into a body row visible.
            for (int edge=0;edge<=int(t.store);++edge) {
                t.a.edge_only=edge;
                setup(t);
                run<true>(t,mode,sms);
                audit(t,mode,false,sms);
            }
        }
        t.a.high=t.a.edge_only=0;
        // Exercise the actual timing specializations before any CUDA events.
        if (t.relevant()) for (int blocks : {sms,3*sms}) {
            for (int high=0; high<(t.store ? 1 : 2); ++high) {
                t.a.high=high;
                setup(t);
                run<false>(t,mode,blocks);
                audit(t,mode,true,blocks);
            }
        }
        t.a.high=0;
    }
    std::printf("VERIFY n=%d case=%s dir=%s tags=2 modes=3 edge_only=%d timed_grids=%d PASS\n",
                t.a.s.n,label(t.which),t.dir(),int(t.store),t.relevant()?2:0);
}

static double middle(std::array<double,6> a) {
    std::sort(a.begin(),a.end());
    return (a[2]+a[3])/2;
}

// Graphs hold exactly the same kernel and fixed arguments as the eager low-tag
// preflight. The fast load path reads only the raw source words. The high tag
// can therefore be tested with the same executable by changing only the input.
static cudaGraphExec_t capture(const Test& t, int mode, int blocks, cudaStream_t stream) {
    cudaGraph_t graph=nullptr;
    CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for (int i=0;i<Reps;++i) run<false>(t,mode,blocks,stream);
    CK(cudaStreamEndCapture(stream,&graph));
    CK(cudaGetLastError());
    if (!graph) fail("null graph");
    size_t count=0;
    CK(cudaGraphGetNodes(graph,nullptr,&count));
    if (count!=Reps) fail("graph node count");
    cudaGraphNode_t nodes[Reps];
    CK(cudaGraphGetNodes(graph,nodes,&count));
    if (count!=Reps) fail("graph node listing");
    for (auto node : nodes) {
        cudaGraphNodeType type;
        CK(cudaGraphNodeGetType(node,&type));
        if (type!=cudaGraphNodeTypeKernel) fail("non-kernel graph node");
    }
    cudaGraphExec_t exec=nullptr;
    CK(cudaGraphInstantiate(&exec,graph,0));
    CK(cudaGraphDestroy(graph));
    CK(cudaGraphUpload(exec,stream));
    CK(cudaStreamSynchronize(stream));
    for (int high=0; high<(t.store ? 1 : 2); ++high) {
        Test probe=t;
        probe.a.high=high;
        setup(probe);
        CK(cudaStreamSynchronize(nullptr));  // publish setup before nonblocking stream
        CK(cudaGraphLaunch(exec,stream));
        CK(cudaStreamSynchronize(stream));   // finish all work before default-stream audit
        audit(probe,mode,true,blocks);
    }
    return exec;
}

static void timing(Test& t, int blocks, cudaEvent_t start, cudaEvent_t stop, cudaStream_t stream) {
    static constexpr int orders[6][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    const Shape s=t.a.s;
    const char* code="RGJ";
    std::array<double,6> samples[3]{};
    if (t.a.high || t.a.edge_only) fail("stale preflight flags");
    cudaGraphExec_t exec[3]{};
    if (stream) {
        CK(cudaStreamSynchronize(nullptr));
        for (int m=0;m<3;++m) exec[m]=capture(t,m,blocks,stream);
        std::printf("GRAPH n=%d case=%s dir=%s grid=%d modes=3 nodes=%d preflight=3 PASS\n",
                    s.n,label(t.which),t.dir(),blocks,Reps);
    }
    for (int row=0;row<6;++row) for (int pos=0;pos<3;++pos) {
        const int m=orders[row][pos];
        setup(t);
        if (stream) {
            CK(cudaStreamSynchronize(nullptr));
            for (int i=0;i<Warm;++i) CK(cudaGraphLaunch(exec[m],stream));
        } else {
            for (int i=0;i<Warm;++i) run<false>(t,m,blocks);
        }
        CK(cudaGetLastError());
        CK(cudaEventRecord(start,stream));
        if (stream) {
            CK(cudaGraphLaunch(exec[m],stream));
        } else {
            for (int i=0;i<Reps;++i) run<false>(t,m,blocks);
        }
        CK(cudaEventRecord(stop,stream));
        CK(cudaGetLastError());
        CK(cudaEventSynchronize(stop));
        float ms=0;
        CK(cudaEventElapsedTime(&ms,start,stop));
        if (!std::isfinite(ms) || ms<=0.f) fail("event interval");
        audit(t,m,true,blocks);
        samples[m][row] = ms*1000./Reps;
        std::printf("S n=%d case=%s dir=%s grid=%d row=%d pos=%d mode=%c ms=%.9g\n",
                    s.n,label(t.which),t.dir(),blocks,row,pos,code[m],ms);
    }
    if (stream) for (auto handle : exec) CK(cudaGraphExecDestroy(handle));
    int bytes=s.tiles()*s.groups()*Bytes;
    for (int m=0;m<3;++m) {
        int commands=s.groups()*(m==Join ? s.tiles() : 2*s.tiles()+(m==Row ? 6*(s.tiles()-s.body()) : 0));
        auto limits=std::minmax_element(samples[m].begin(),samples[m].end());
        double med=middle(samples[m]);
        std::printf("TIME n=%d case=%s dir=%s grid=%d mode=%c commands=%d requested_B=%d valid_B=%d"
                    " min_us=%.6f median_us=%.6f max_us=%.6f req_GB_s=%.3f\n",
                    s.n,label(t.which),t.dir(),blocks,code[m],commands,bytes,s.n*s.n*256*s.groups(),
                    *limits.first,med,*limits.second,bytes/(med*1000.));
    }
    for (int old : {Row,Group}) {
        std::array<double,6> cuts{};
        double sum=0;
        int wins=0;
        for (int r=0;r<6;++r) {
            cuts[r]=samples[old][r]-samples[Join][r];
            sum+=std::log(samples[old][r]/samples[Join][r]);
            wins+=cuts[r]>0;
        }
        auto limits=std::minmax_element(cuts.begin(),cuts.end());
        std::printf("DELTA n=%d case=%s dir=%s grid=%d old=%c new=J pairs=6 wins=%d gm=%.6f"
                    " min_us=%.6f median_us=%.6f max_us=%.6f\n",
                    s.n,label(t.which),t.dir(),blocks,code[old],wins,std::exp(sum/6),
                    *limits.first,middle(cuts),*limits.second);
    }
}

int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    bool graph=argc==2 && !std::strcmp(argv[1],"--graph");
    bool measure=graph || (argc==2 && !std::strcmp(argv[1],"--time"));
    if (argc!=1 && !measure) fail("usage: ./transfer [--time|--graph]");
    CK(cudaSetDevice(0));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p,0));
    if (p.major!=9 || p.minor!=0 || p.multiProcessorCount<1) fail("requires sm_90a Hopper");
    int sms=p.multiProcessorCount, runtime, driver;
    CK(cudaRuntimeGetVersion(&runtime));
    CK(cudaDriverGetVersion(&driver));
    std::printf("TRANSFER sm=90 sms=%d runtime=%d driver=%d timing=%d warm=%d reps=%d%s gpu=%s\n",
                sms,runtime,driver,int(measure),Warm,Reps,graph ? " graph=16" : "",p.name);
    void* addr=nullptr;
    cudaDriverEntryPointQueryResult status;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&addr,12000,cudaEnableDefault,&status));
    if (!addr || status!=cudaDriverEntryPointSuccess) fail("cuTensorMapEncodeTiled unavailable");
    auto encode=reinterpret_cast<Encode>(addr);
    Word *pool=nullptr, *witness=nullptr;
    Fault* fault=nullptr;
    CK(cudaMalloc(&pool,(400*400*512+2*Guard)*sizeof(Word)));
    CK(cudaMalloc(&witness,2500*3*sizeof(Word)));
    CK(cudaMalloc(&fault,sizeof(Fault)));
    std::vector<Test> cases;
    for (int n : {200,400}) for (int c=0;c<5;++c) for (bool store : {false,true}) {
        if (c==2 && store) continue; // flattened body is a read-only control
        Test t{};
        t.which=c; t.store=store;
        t.a={shape(n,c),0,0,pool+Guard,witness,fault};
        for (int m=0;m<3;++m) t.maps[m]=make_maps(encode,t.a.s,t.a.data,m);
        cases.push_back(t);
    }
    for (auto& t:cases) verify(t,sms);
    std::printf("PREFLIGHT cases=%zu PASS\n",cases.size());
    int suites=0;
    if (measure) {
        cudaEvent_t start,stop;
        CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
        cudaStream_t stream=nullptr;
        if (graph) CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for (auto& t:cases) if (t.relevant()) for (int blocks : {sms,3*sms}) {
            timing(t,blocks,start,stop,stream);
            ++suites;
        }
        if (stream) CK(cudaStreamDestroy(stream));
        CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop));
    }
    CK(cudaFree(fault)); CK(cudaFree(witness)); CK(cudaFree(pool));
    std::printf("PASS transfer cases=%zu suites=%d samples=%d\n",cases.size(),suites,suites*18);
}
