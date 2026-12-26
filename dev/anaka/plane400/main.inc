#include <vector>
#include <cstring>
#include <algorithm>
namespace testplane {
using word = uint16_t;
using Vec = std::vector<word>;
constexpr int n=400, channels=128, area=n*n, elems=area*channels, gap=512;
constexpr int ln_elements=area*16, repeat=16, rounds=10;
static_assert(tin90::Size==230456);
[[noreturn]] void fail(int line,const char* reason) {
  std::fprintf(stderr,"FAIL %d %s\n",line,reason);
  std::exit(11);
}
#define TEST(cond) do { if(!(cond)) testplane::fail(__LINE__,#cond); } while(0)
#define CALL(cmd) do { cudaError_t status_=(cmd); if(status_!=cudaSuccess) \
  testplane::fail(__LINE__,cudaGetErrorString(status_)); } while(0)

CUtensorMap map(void* device, CUtensorMapDataType type,
                std::array<cuuint64_t,3> dim, std::array<cuuint64_t,2> bytes,
                std::array<cuuint32_t,3> box, bool swizzle) {
  using Fn = CUresult(*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                         const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                         const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                         CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  void* ptr=nullptr;
  cudaDriverEntryPointQueryResult state{};
  CALL(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&ptr,12000,cudaEnableDefault,&state));
  TEST(ptr && state==cudaDriverEntryPointSuccess);
  auto encode=reinterpret_cast<Fn>(ptr);
  CUtensorMap t{};
  const cuuint32_t step[]={1,1,1};
  TEST(encode(&t,type,3,device,dim.data(),bytes.data(),box.data(),step,
              CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
              CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS);
  return t;
}
template<class T>
T* alloc(int size) {
  T* ptr=nullptr;
  CALL(cudaMalloc(&ptr,size*sizeof(T)));
  return ptr;
}
void initialize(word* dst,int count,uint32_t seed,bool activation) {
  Vec values(count);
  for(auto& v:values) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    // Finite, signed and nonperiodic. The small half weights keep the products finite.
    v=(seed&0x8000u) | (activation ? (0x3400u + (seed&0xfffu)) : (0x2000u+(seed&0xfffu)));
  }
  CALL(cudaMemcpy(dst,values.data(),2*count,cudaMemcpyHostToDevice));
}

struct Buffer {
  int size;
  word* ptr;
  PlaneMemory storage[3];
  bool vmm;
  explicit Buffer(int count, bool use_vmm=false): size(count), ptr(nullptr), vmm(use_vmm) {
    if (vmm) {
      for (int i=0;i<3;++i) TEST(storage[i].reserve(2*(count+2*gap),i==1));
      select(0);
    } else ptr=alloc<word>(count+2*gap);
  }
  void select(int arm) {
    TEST(vmm);
    ptr=static_cast<word*>(storage[arm==4 ? 1 : arm==5 ? 2 : 0].data());
    TEST(ptr && !(reinterpret_cast<uintptr_t>(ptr)&1023));
  }
  word* data() const { return ptr+gap; }
  void poison() { CALL(cudaMemset(ptr,0xff,2*(size+2*gap))); }
  Vec read(bool active=true,bool fp16=false) const {
    Vec host(size+2*gap);
    CALL(cudaMemcpy(host.data(),ptr,2*host.size(),cudaMemcpyDeviceToHost));
    for(int k=0;k<gap;++k) TEST(host[k]==0xffffu && host[gap+size+k]==0xffffu);
    const unsigned bits=fp16 ? 0x7c00u : 0x7f80u;
    for(int k=gap;k<gap+size;++k) TEST(active ? (host[k]&bits)!=bits : host[k]==0xffffu);
    return host;
  }
  void destroy() {
    if (vmm) for(auto& obj:storage) obj.release();
    else CALL(cudaFree(ptr));
    ptr=nullptr;
  }
};
struct Record {
  Vec a,b,p,extra;
  bool operator==(const Record& rhs) const {
    return a==rhs.a && b==rhs.b && p==rhs.p && extra==rhs.extra;
  }
};
uint64_t fingerprint(const Vec& words) {
  uint64_t h=0xcbf29ce484222325ull;
  for(auto x:words) h=(h^x)*0x100000001b3ull;
  return h;
}
struct Pair {
  word *input=alloc<word>(elems),*wt=alloc<word>(128*512),*lw=alloc<word>(16*128);
  float *mask=alloc<float>(area);
  Buffer a{elems,true},b{elems,true},p{elems},extra{ln_elements};
  tin90::EdgeParams producer{};
  ctr4s::Params product{};
  void init(int trans,bool aux,int seed) {
    initialize(input,elems,0xee68711du+seed,true);
    initialize(wt,128*512,0x8549fd91u+seed,false);
    initialize(lw,16*128,0x89ab10ddu+seed,false);
    std::vector<float> mask_values(area,1.f);
    if(seed>=2) for(int t=0;t<area;t+=193) mask_values[t]=0.f;
    CALL(cudaMemcpy(mask,mask_values.data(),area*4,cudaMemcpyHostToDevice));
    auto& e=producer;
    e={};
    e.L=e.Lp=n; e.T=bool(trans); e.pk=true; e.edgeRot=1; e.wLate=1;
    e.mask=seed>=2?mask:nullptr;
    tin90::setTilesRow(e,n/64);
    e.body=n*e.tilesRow;
    e.tiles=e.body+(n+3)/4;
    if(aux) {
      e.lnhW=reinterpret_cast<uint4*>(lw);
      e.lnhOut=reinterpret_cast<float*>(extra.data());
      e.lnhStride=area; e.lnhHalf=1;
    }
    select(0);
  }
  void select(int arm) {
    a.select(arm); b.select(arm);
    auto& e=producer;
    const bool trans=e.T;
    constexpr auto bf=CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    constexpr auto fp=CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    auto ab=[&](word* ptr, unsigned w, unsigned h, unsigned c, bool sw) {
      return map(ptr,bf,{n,n,128},{n*2,area*2},{w,h,c},sw);
    };
    const unsigned fast=128*2,slow=fast*n;
    e.mp=map(input,bf,{128,n,n},{fast,slow},{64,trans?1u:64u,trans?64u:1u},true);
    e.mt=map(input,bf,{128,n,n},{trans?slow:fast,trans?fast:slow},{64,16,4},true);
    e.ma=ab(a.data(),64,1,64,true);
    e.mb=ab(b.data(),64,1,64,true);
    e.aEdge=ab(a.data(),16,4,64,false);
    e.bEdge=ab(b.data(),16,4,64,false);
    e.mw=map(wt,fp,{128,512,1},{256,512*256},{64,256,1},true);
    auto& q=product;
    q.ma=ab(trans?b.data():a.data(),64,128,1,true);
    q.mb=ab(trans?a.data():b.data(),64,208,1,true);
    q.mp=ab(p.data(),208,64,1,false);
    q.MT=4; q.NT=2; q.tiles=1024; q.kt=7; q.trig=0; q.alpha=1.f;
  }

  void clear() { a.poison();b.poison();p.poison();extra.poison(); }
  Record read() const {
    return {a.read(),b.read(),p.read(),extra.read(producer.lnhW!=nullptr,true)};
  }
  void run(int arm,bool cross,cudaStream_t stream) {
    TEST(product.MT==4 && product.NT==2 && product.tiles==1024 && product.kt==7);
    if(arm==0 || arm==3 || arm==4 || arm==5) tin90::ref<<<132,384,tin90::Size,stream>>>(producer);
    else if(arm==1) tin90::early<<<132,384,tin90::Size,stream>>>(producer);
    else if(arm==2) tin90::late<<<132,384,tin90::Size,stream>>>(producer);
    else fail(__LINE__,"arm");
    CALL(cudaGetLastError());
    if (cross) ctr4s::cross4sK<1><<<132,384,ctr4s::SMEM,stream>>>(product);
    else ctr4s::contract4sK<1><<<132,384,ctr4s::SMEM,stream>>>(product);
    CALL(cudaGetLastError());
  }
  void destroy() {
    a.destroy();b.destroy();p.destroy();extra.destroy();
    CALL(cudaFree(input)); CALL(cudaFree(wt)); CALL(cudaFree(lw)); CALL(cudaFree(mask));
  }
};
template<class K> void setup(int id,K fn,int bytes) {
  CALL(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
  cudaFuncAttributes attr{};
  CALL(cudaFuncGetAttributes(&attr,fn));
  int blocks=0;
  CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,384,bytes));
  std::printf("SETUP id=%d reg=%d smem=%d local=%zu resident=%d\n",id,attr.numRegs,bytes,attr.localSizeBytes,blocks);
  TEST(blocks==1 && attr.localSizeBytes==0 && attr.maxThreadsPerBlock>=384);
}
Record verify(Pair& x,int k,cudaStream_t s) {
  x.init(k&1,k==0||k==3,k);
  Record baseline;
  for(int group=0;group<2;++group) for(int arm: {0,1,2,4,5}) {
    if(group && arm>=4) continue;
    x.select(arm);
    x.clear();
    CALL(cudaDeviceSynchronize());
    x.run(arm,bool(group),s);
    CALL(cudaStreamSynchronize(s));
    auto out=x.read();
    if (!group && !arm) {
      int nz=0;
      for(int i=gap;i<gap+elems;++i) {
        TEST(!((out.a[i]|out.b[i])&7u));
        nz+=bool(out.p[i]&0x7fffu);
      }
      TEST(nz>elems/2);
    }
    std::printf("DATA k=%d cross=%d arm=%d A=%016llx B=%016llx P=%016llx U=%016llx\n",
       k,group,arm,(unsigned long long)fingerprint(out.a),(unsigned long long)fingerprint(out.b),
       (unsigned long long)fingerprint(out.p),(unsigned long long)fingerprint(out.extra));
    if(!arm && !group) baseline=std::move(out);
    else TEST(baseline==out);
  }
  return baseline;
}
cudaGraphExec_t capture(Pair* x,const Record* baselines,int arm,bool cross,cudaStream_t s) {
  for(int i=0;i<2;++i) x[i].select(arm);
  cudaGraph_t graph=nullptr;
  CALL(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
  // Two orientations, opposite X/Y roles, separate inputs and output addresses.
  for(int i=0;i<repeat;++i) x[i&1].run(arm,cross,s);
  CALL(cudaStreamEndCapture(s,&graph));
  size_t count=0;
  CALL(cudaGraphGetNodes(graph,nullptr,&count));
  TEST(count==2*repeat);
  cudaGraphNode_t nodes[2*repeat];
  CALL(cudaGraphGetNodes(graph,nodes,&count));
  for(auto node:nodes) {
    cudaGraphNodeType kind;
    CALL(cudaGraphNodeGetType(node,&kind));
    TEST(kind==cudaGraphNodeTypeKernel);
  }
  cudaGraphExec_t exec=nullptr;
  CALL(cudaGraphInstantiate(&exec,graph,0));
  CALL(cudaGraphDestroy(graph));
  CALL(cudaGraphUpload(exec,s));
  CALL(cudaStreamSynchronize(s));
  for(int i=0;i<2;++i) x[i].clear();
  CALL(cudaDeviceSynchronize());
  CALL(cudaGraphLaunch(exec,s));
  CALL(cudaStreamSynchronize(s));
  for(int i=0;i<2;++i) TEST(x[i].read()==baselines[i]);
  std::printf("GRAPH cross=%d arm=%d nodes=%zu verified=2\n",int(cross),arm,count);
  return exec;
}

void timing(Pair* x,const Record* gold,bool cross,cudaStream_t s) {
  const int pairs=cross ? 3 : 5;
  std::vector<cudaGraphExec_t> exec(pairs+1);
  for (int i=0;i<=pairs;++i) exec[i]=capture(x,gold,i,cross,s);
  constexpr int rotations[5]={0,1,4,2,3};
  const int nr=cross ? 12 : rounds;
  cudaEvent_t a,b;
  CALL(cudaEventCreate(&a)); CALL(cudaEventCreate(&b));
  for(int z=0;z<10;++z) for(auto op:exec) CALL(cudaGraphLaunch(op,s));
  CALL(cudaStreamSynchronize(s));
  for(int r=0;r<nr;++r) for(int pos=0;pos<pairs;++pos) {
    const int ord=(r/pairs)&1 ? pairs-1-pos : pos;
    const int pair=1+((cross ? ord : rotations[ord])+r)%pairs;
    const bool flip=(r&1)!=0;
    for(int slot=0;slot<4;++slot) {
      const int use=((slot==1 || slot==2)!=flip) ? pair : 0;
      CALL(cudaGraphLaunch(exec[use],s));
      CALL(cudaEventRecord(a,s));
      CALL(cudaGraphLaunch(exec[use],s));
      CALL(cudaEventRecord(b,s));
      CALL(cudaEventSynchronize(b));
      float ms=0;
      CALL(cudaEventElapsedTime(&ms,a,b));
      TEST(ms>0 && ms<1000.f);
      std::printf("TIME cross=%d round=%d pos=%d pair=%d slot=%d use=%d ms=%.9f\n",int(cross),r,pos,pair,slot,use,ms);
    }
  }
  for(int arm: {0,4,5}) for(int i=0;i<2;++i) {
    if(cross && arm>=4) continue;
    x[i].select(arm);
    TEST(x[i].read()==gold[i]);
  }
  for(auto op:exec) CALL(cudaGraphExecDestroy(op));
  CALL(cudaEventDestroy(a)); CALL(cudaEventDestroy(b));
}
} // namespace testplane
int main(int argc,char** argv) {
  using namespace testplane;
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  const bool measure=argc==2 && std::strcmp(argv[1],"--graph")==0;
  TEST(measure || argc==1);
  CALL(cudaSetDevice(0));
  cudaDeviceProp p{};
  CALL(cudaGetDeviceProperties(&p,0));
  int runtime,driver;
  CALL(cudaRuntimeGetVersion(&runtime)); CALL(cudaDriverGetVersion(&driver));
  std::printf("PLANE n=400 sms=%d l2=%d runtime=%d driver=%d timing=%d rounds=%d reps=%d gpu=%s\n",
         p.multiProcessorCount,p.l2CacheSize,runtime,driver,int(measure),rounds,repeat,p.name);
  TEST(p.major==9 && p.minor==0 && p.multiProcessorCount==132);
  setup(0,tin90::ref,tin90::Size);
  setup(1,tin90::early,tin90::Size);
  setup(2,tin90::late,tin90::Size);
  setup(3,ctr4s::contract4sK<1>,ctr4s::SMEM);
  setup(4,ctr4s::cross4sK<1>,ctr4s::SMEM);
  TEST(compression_supported());
  cudaStream_t stream;
  CALL(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  Pair x[2];
  std::puts("VMM handles=12 ordinary=8 compressed=4 checked=12");
  verify(x[0],2,stream);
  verify(x[1],3,stream);
  Record base[2]={verify(x[0],0,stream),verify(x[1],1,stream)};
  if(measure) {
    timing(x,base,false,stream);
    timing(x,base,true,stream);
  }
  for(auto& item:x) item.destroy();
  CALL(cudaStreamDestroy(stream));
  std::printf("PASS plane cases=4 timings=%d\n",measure?rounds*5*4+12*3*4:0);
  return 0;
}
