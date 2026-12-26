#include <vector>
#include <cstring>
#include <algorithm>
namespace testplane {
using word = uint16_t;
using Vec = std::vector<word>;
constexpr int n=400, channels=128, area=n*n, elems=area*channels, gap=512;
constexpr int ln_elements=area*16, repeat=16, rounds=12;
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
void initialize(word* dst,int count,uint32_t seed,bool bf) {
  Vec values(count);
  for(auto& v:values) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    // Finite, signed and nonperiodic. The small half weights keep the products finite.
    v=(seed&0x8000u) | (bf ? (0x3d80u + (seed&0x1ffu)) : (0x2000u+(seed&0xfffu)));
  }
  CALL(cudaMemcpy(dst,values.data(),2*count,cudaMemcpyHostToDevice));
}

struct Buffer {
  int size;
  word* ptr;
  explicit Buffer(int count): size(count), ptr(alloc<word>(count+2*gap)) {}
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
  void destroy() { CALL(cudaFree(ptr)); }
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
  Buffer a{elems},b{elems},p{elems},extra{ln_elements};
  tin90::EdgeParams producer{};
  ctr4s::Params product{};
  sq200::Params square{};
  sq192::Params rotated{};
  void init(int trans,bool aux,int seed) {
    initialize(input,elems,0xee68711du+seed,true);
    initialize(wt,128*512,0x8549fd91u+seed,false);
    initialize(lw,16*128,0x89ab10ddu+seed,false);
    std::vector<float> mask_values(area,1.f);
    if(seed>=2) for(int t=0;t<area;t+=193) mask_values[t]=0.f;
    CALL(cudaMemcpy(mask,mask_values.data(),area*4,cudaMemcpyHostToDevice));
    constexpr auto bf=CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    constexpr auto fp=CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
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
    auto* x=trans?b.data():a.data();
    auto* y=trans?a.data():b.data();
    square={ab(x,64,200,1,true), ab(y,64,200,1,true), ab(p.data(),200,64,1,false),p.data(),q.alpha};
    rotated={ab(x,64,192,1,true),ab(y,64,208,1,true),ab(y,64,192,1,true),ab(x,64,208,1,true),
             ab(x,64,16,1,true),ab(y,64,16,1,true),ab(p.data(),200,64,1,false),ab(p.data(),64,200,1,true),p.data(),q.alpha};
  }

  void clear() { a.poison();b.poison();p.poison();extra.poison(); }
  Record read() const {
    return {a.read(),b.read(),p.read(),extra.read(producer.lnhW!=nullptr,true)};
  }
  void direct(int k) {
    Vec row(elems);
    for (int j=0;j<2;++j) {
      uint32_t seed=0x6e55d8c9u+5417u*k+37u*j;
      for (int i=0;i<elems;++i) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        const int z=i%400;
        word sign=word(seed&0x8000u);
        if(k==2) {
          sign=word(((i/400+j*z)&1)<<15);
          row[i]=sign | (z<384 ? (((z/2)%11==0) ? 0 : (0x3e80u+(i/400)%127)) : (0x3a80u+seed%128));
        } else if(k==3) {
          row[i]=sign | (z>=384 ? (0x3f00u+seed%256) : 0u);
        } else {
          row[i]=sign | ((k==0 ? 0x3c00u : 0x3700u)+seed%(k==0 ? 1152 : 4224));
        }
      }
      CALL(cudaMemcpy(j?b.data():a.data(),row.data(),2*elems,cudaMemcpyHostToDevice));
    }
    const float scale[4]={1.f,-0.275f,0.125f,1.f};
    product.alpha=square.alpha=rotated.alpha=scale[k];
  }
  void run(bool pair,int arm,cudaStream_t stream) {
    if(pair) {
      tin90::ref<<<132,384,tin90::Size,stream>>>(producer);
      CALL(cudaGetLastError());
    }
    if(arm==0 || arm==3) ctr4s::contract4sK<1><<<132,384,ctr4s::SMEM,stream>>>(product);
    else if(arm==1) sq200::squareK<<<132,512,sq200::SMEM,stream>>>(square);
    else if(arm==2) sq192::squareK<<<132,384,sq192::SMEM,stream>>>(rotated);
    else fail(__LINE__,"arm");
    CALL(cudaGetLastError());
  }
  void destroy() {
    a.destroy();b.destroy();p.destroy();extra.destroy();
    CALL(cudaFree(input)); CALL(cudaFree(wt)); CALL(cudaFree(lw)); CALL(cudaFree(mask));
  }
};
template<class K> void setup(int id,K fn,int bytes,int threads) {
  CALL(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
  cudaFuncAttributes attr{};
  CALL(cudaFuncGetAttributes(&attr,fn));
  int limit=0;
  CALL(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,0));
  TEST(attr.sharedSizeBytes+bytes<=size_t(limit));
  int blocks=0;
  CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,threads,bytes));
  std::printf("SETUP id=%d reg=%d smem=%d local=%zu resident=%d\n",id,attr.numRegs,bytes,attr.localSizeBytes,blocks);
  TEST(blocks==1 && attr.localSizeBytes==0 && attr.maxThreadsPerBlock>=threads);
}
Record verify(Pair& x,bool pair,int k,cudaStream_t s) {
  x.init(k&1,pair && (k==0||k==3),k);
  x.clear();
  Vec oldA,oldB;
  if(!pair) { x.direct(k); oldA=x.a.read(); oldB=x.b.read(); }
  Record baseline;
  for(int arm=0;arm<3;++arm) {
    if(pair) x.clear(); else x.p.poison();
    CALL(cudaDeviceSynchronize());
    x.run(pair,arm,s);
    CALL(cudaStreamSynchronize(s));
    auto out=x.read();
    if(pair) {
      for(int i=gap;i<gap+elems;++i) TEST(!((out.a[i]|out.b[i])&7u));
    } else TEST(out.a==oldA && out.b==oldB);
    std::printf("DATA pair=%d k=%d arm=%d A=%016llx B=%016llx P=%016llx U=%016llx\n",
       int(pair),k,arm,(unsigned long long)fingerprint(out.a),(unsigned long long)fingerprint(out.b),
       (unsigned long long)fingerprint(out.p),(unsigned long long)fingerprint(out.extra));
    if(arm==0) baseline=std::move(out);
    else {
      if(out.p!=baseline.p) {
        for(int i=0;i<elems;++i) if(out.p[gap+i]!=baseline.p[gap+i]){
          std::fprintf(stderr,"DIFF plane=%d row=%d col=%d got=%04x expected=%04x\n",
             i/area,i/n%n,i%n,unsigned(out.p[gap+i]),unsigned(baseline.p[gap+i])); break;
        }
      }
      TEST(baseline==out);
    }
  }
  return baseline;
}
cudaGraphExec_t capture(Pair* x,const Record* baselines,bool pair,int arm,cudaStream_t s) {
  cudaGraph_t graph=nullptr;
  CALL(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
  // Two orientations, opposite X/Y roles, separate inputs and output addresses.
  for(int i=0;i<repeat;++i) x[i&1].run(pair,arm,s);
  CALL(cudaStreamEndCapture(s,&graph));
  size_t count=0;
  CALL(cudaGraphGetNodes(graph,nullptr,&count));
  TEST(count==(pair?2:1)*repeat);
  cudaGraphNode_t nodes[2*repeat];
  CALL(cudaGraphGetNodes(graph,nodes,&count));
  for(size_t j=0;j<count;++j) {
    cudaGraphNodeType kind;
    CALL(cudaGraphNodeGetType(nodes[j],&kind));
    TEST(kind==cudaGraphNodeTypeKernel);
  }
  cudaGraphExec_t exec=nullptr;
  CALL(cudaGraphInstantiate(&exec,graph,0));
  CALL(cudaGraphDestroy(graph));
  CALL(cudaGraphUpload(exec,s));
  CALL(cudaStreamSynchronize(s));
  for(int i=0;i<2;++i) { if(pair) x[i].clear(); else x[i].p.poison(); }
  CALL(cudaDeviceSynchronize());
  CALL(cudaGraphLaunch(exec,s));
  CALL(cudaStreamSynchronize(s));
  for(int i=0;i<2;++i) TEST(x[i].read()==baselines[i]);
  std::printf("GRAPH pair=%d arm=%d nodes=%zu verified=2\n",int(pair),arm,count);
  return exec;
}

void timing(Pair* x,const Record* gold,bool pair,cudaStream_t s) {
  cudaGraphExec_t exec[4]{};
  for (int i=0;i<4;++i) exec[i]=capture(x,gold,pair,i,s);
  constexpr int orders[][3]={{1,2,3},{3,2,1},{2,3,1},{1,3,2},{3,1,2},{2,1,3}};
  cudaEvent_t a,b;
  CALL(cudaEventCreate(&a)); CALL(cudaEventCreate(&b));
  for(int z=0;z<10;++z) for(auto op:exec) CALL(cudaGraphLaunch(op,s));
  CALL(cudaStreamSynchronize(s));
  for(int r=0;r<rounds;++r) for(int pos=0;pos<3;++pos) {
    const int test=orders[r%6][pos];
    const bool flip=bool((r&1)^(r/6));
    for(int slot=0;slot<4;++slot) {
      const int use=((slot==1 || slot==2)!=flip) ? test : 0;
      CALL(cudaGraphLaunch(exec[use],s));
      CALL(cudaEventRecord(a,s));
      CALL(cudaGraphLaunch(exec[use],s));
      CALL(cudaEventRecord(b,s));
      CALL(cudaEventSynchronize(b));
      float ms=0;
      CALL(cudaEventElapsedTime(&ms,a,b));
      TEST(ms>0 && ms<1000.f);
      std::printf("TIME pair=%d round=%d pos=%d test=%d slot=%d use=%d ms=%.9f\n",int(pair),r,pos,test,slot,use,ms);
    }
  }
  for(int i=0;i<2;++i) TEST(x[i].read()==gold[i]);
  for(auto op:exec) CALL(cudaGraphExecDestroy(op));
  CALL(cudaEventDestroy(a)); CALL(cudaEventDestroy(b));
}
} // namespace testplane
int main(int argc,char** argv) {
  using namespace testplane;
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  const bool measure=argc==2 && std::strcmp(argv[1],"--graph")==0;
  TEST(measure);
  CALL(cudaSetDevice(0));
  cudaDeviceProp p{};
  CALL(cudaGetDeviceProperties(&p,0));
  int runtime,driver;
  CALL(cudaRuntimeGetVersion(&runtime)); CALL(cudaDriverGetVersion(&driver));
  std::printf("SQUARE n=400 sms=%d l2=%d runtime=%d driver=%d timing=%d rounds=%d reps=%d gpu=%s\n",
         p.multiProcessorCount,p.l2CacheSize,runtime,driver,int(measure),rounds,repeat,p.name);
  TEST(p.major==9 && p.minor==0 && p.multiProcessorCount==132);
  setup(0,tin90::ref,tin90::Size,384);
  setup(1,ctr4s::contract4sK<1>,ctr4s::SMEM,384);
  setup(2,sq200::squareK,sq200::SMEM,512);
  setup(3,sq192::squareK,sq192::SMEM,384);
  cudaStream_t stream;
  CALL(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  Pair x[4];
  Record base[4];
  for(int mode=0;mode<2;++mode) for(int k:{2,3,0,1}) {
    int i=2*mode+(k&1);
    auto obs=verify(x[i],bool(mode),k,stream);
    if(k<2) base[i]=std::move(obs);
  }
  timing(x,base,false,stream);
  timing(x+2,base+2,true,stream);
  for(auto& item:x) item.destroy();
  CALL(cudaStreamDestroy(stream));
  std::printf("PASS square cases=8 timings=%d\n",rounds*24);
  return 0;
}
