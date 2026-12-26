#include <vector>
#include <array>
#include <cstring>
#include <algorithm>
#include <utility>

namespace harness {
using namespace wide200;
using Elem=uint16_t;
using Vec=std::vector<Elem>;
constexpr int m=1008, live=1000, k0=768, k1=1536, n0=3072, reps=24, rounds=12;
constexpr int gap=512;
constexpr int siteK[]={k0,k0,k0,k1}, siteN[]={n0,k0,n0,k0};
static_assert(sizeof(half)==sizeof(Elem));
[[noreturn]] void fail(int line,const char* why) {
  std::fprintf(stderr,"Failed line %d %s\n",line,why);
  std::exit(5);
}
#define REQUIRE(x) do {if(!(x)) harness::fail(__LINE__,#x);} while(0)
#define RUN(x) do { auto err_=(x); if(err_!=cudaSuccess) harness::fail(__LINE__,cudaGetErrorString(err_)); } while(0)

struct Buffer {
  int size;
  Elem* raw=nullptr;
  explicit Buffer(int n):size(n) {
    RUN(cudaMalloc(&raw,2*(size+2*gap)));
    RUN(cudaMemset(raw,0xff,2*(size+2*gap)));
  }
  Buffer(const Buffer&)=delete;
  void put(const Vec& v) const {
    REQUIRE(int(v.size())==size);
    RUN(cudaMemcpy(data(),v.data(),2*size,cudaMemcpyHostToDevice));
  }
  void clear() const { RUN(cudaMemset(data(),0xff,2*size)); }
  half* data() const { return reinterpret_cast<half*>(raw+gap); }
  uint4* ptr() const { return reinterpret_cast<uint4*>(raw+gap); }
  Vec read(bool finite=false) const {
    Vec v(size+2*gap);
    RUN(cudaMemcpy(v.data(),raw,2*v.size(),cudaMemcpyDeviceToHost));
    for(int i=0;i<gap;++i) REQUIRE(v[i]==0xffff && v[gap+size+i]==0xffff);
    if(finite) for(int j=gap;j<gap+size;++j) REQUIRE((v[j]&0x7c00)!=0x7c00);
    v.erase(v.begin(),v.begin()+gap); v.resize(size);
    return v;
  }
  ~Buffer(){if(raw) RUN(cudaFree(raw));}
};

uint64_t fp(const Vec& x) {
  uint64_t v=0xcbf29ce484222325ull;
  for(auto b:x)v=(v^b)*0x100000001b3ull;
  return v;
}
uint32_t random32(uint32_t& state) {
  state^=state<<13; state^=state>>17; state^=state<<5; return state;
}
Vec dense(int rows,int K,int key,int site,int kind,bool weight) {
  Vec res(rows*K);
  uint32_t rnd=0x313f976bu ^ (key*37037u + site*29u + 13u*kind + 7919u*weight);
  for(int r=0;r<rows;++r) for(int c=0;c<K;++c) {
    unsigned u=random32(rnd);
    unsigned mag=(weight?0x1c00u:0x2400u)+(u&0xbffu);
    unsigned sign=(u>>16)&0x8000u;
    if(kind==1) {
      if(weight) mag=(c==(r*37+11*site+9)%K)?0x3800u:0;
      else mag=0x2c00+(u%1024u);
    } else if(kind==2) {
      mag=(weight?0x2400u:0x3000u)+(u&0x3ff);
      if(weight && ((r%192)==64 || (r%192)==95 || (r%192)==96 || (r%192)==127))
        mag=0x2c00u+((c*7u+r*3u)&1023u);
      if((c&15)==0 && (r&3)==0)mag=0;
    } else if(kind==3) {
      mag=(c>=K-64 || c<64)?0x2800u+(u&0x7ffu):0;
    }
    if(!weight && r>=live) { mag=kind==2?0x3400u+(u&0x3ffu):0; sign=0; }
    res[r*K+c]=Elem(mag|sign);
  }
  return res;
}
// 8-by-8 core and 8-by-64 preswizzled activation layouts.
Vec reorder(const Vec& v,int K,bool sw,bool unpack=false) {
  REQUIRE(v.size()%(8*K)==0);
  Vec out(v.size());
  for(int r=0;r<int(v.size())/K;++r) for(int c=0;c<K;c+=8) {
    int orig=r*K+c;
    int idx=8*((r/8)*K+(sw?((c/64)*64+(r&7)*8+(((c/8)&7)^(r&7))):c+(r&7)));
    std::memcpy(out.data()+(unpack?orig:idx),v.data()+(unpack?idx:orig),16);
  }
  return out;
}
void equal(const Vec& x,const Vec& y,int idx,int site,int arm) {
  REQUIRE(x.size()==y.size());
  if(std::memcmp(x.data(),y.data(),2*x.size())) {
    auto it=std::mismatch(x.begin(),x.end(),y.begin());
    std::fprintf(stderr,"Mismatch idx=%d site=%d arm=%d at %zu expected %04x observed %04x\n",idx,site,arm,
                 size_t(it.first-x.begin()),unsigned(*it.first),unsigned(*it.second));
    fail(__LINE__,"parity");
  }
}
struct Input {
  Buffer src{m*k0},plain{m*k0},packed{m*k0};
  Vec original,ref;
  void init(int id,int site,int kind) {
    original=dense(m,k0,id,site,kind,false);
    ref=reorder(original,k0,site!=1);
    src.put(original); plain.put(original); packed.put(ref);
  }
  void prep(bool use) {
    // Both writers leave the last eight rows untouched.
    auto& x=use?packed:plain;
    RUN(cudaMemset(x.data(),0xff,2*live*k0));
  }
  void audit(int id,int site){
    equal(original,src.read(),id,site,0);
    equal(original,plain.read(),id,site,1);
    equal(ref,packed.read(),id,site,2);
  }
};
struct Weights {
  int width,height;
  Buffer plain,packed;
  uint64_t a=0,b=0;
  explicit Weights(int site):width(siteK[site]),height(siteN[site]),plain(width*height),packed(width*height){}
  void init(int id,int site,int kind) {
    auto x=dense(height,width,id,site,kind,true);
    auto y=reorder(x,width,false);
    plain.put(x); packed.put(y);
    a=fp(x); b=fp(y);
  }
  void audit(){
    REQUIRE(a==fp(plain.read()) && b==fp(packed.read()));
  }
};
using Record=std::array<Vec,4>;
struct Batch {
  Input A,B,C;
  Weights WQ{0},WO{1},WU{2},WD{3};
  Buffer YQ{m*n0}, YO{m*k0}, YU{m*k1}, YD{m*k0};
  int id;
  void exchange() {
    for(auto* x:{&A,&B,&C})std::swap(x->plain.raw,x->packed.raw);
    for(auto* w:{&WQ,&WO,&WU,&WD})std::swap(w->plain.raw,w->packed.raw);
  }
  void init(int i,int kind) {
    id=i;
    A.init(i,0,kind); B.init(i,1,kind); C.init(i,2,kind);
    WQ.init(i,0,kind); WO.init(i,1,kind); WU.init(i,2,kind); WD.init(i,3,kind);
  }
  void verifyInputs() {
    A.audit(id,0); B.audit(id,1); C.audit(id,2);
    WQ.audit(); WO.audit(); WU.audit(); WD.audit();
  }
  void clear(bool fed,bool act,bool q) {
    if(q)YQ.clear();
    YO.clear();YU.clear();YD.clear();
    if(fed){if(q)A.prep(act);B.prep(act);C.prep(act);}
  }
  Record observe(bool act,bool q) {
    Record result;
    if(q) result[0]=YQ.read(true);
    result[1]=YO.read(true);
    auto up=YU.read(true);
    result[2]=act?reorder(up,k1,false,true):std::move(up);
    result[3]=YD.read(true);
    return result;
  }
};

bool acts(int arm) { return arm==2 || arm==4; }
template<class Kernel> void setup(Kernel f,int threads) {
  RUN(ctl295::setup(f));
  cudaFuncAttributes attr{};
  RUN(cudaFuncGetAttributes(&attr,f));
  REQUIRE(attr.localSizeBytes==0 && attr.maxThreadsPerBlock>=threads);
  int count=0;
  RUN(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,f,threads,ctl295::smem));
  REQUIRE(count==1);
}
void setupAll() {
  for(auto f:{ctl295::q,q1,q2,q4})setup(f,256);
  for(auto f:{ctl295::u,u1,u2,u4})setup(f,256);
  for(auto f:{ctl295::o,o1,o2,o4,ctl295::d,d1,d2,d4})setup(f,128);
  for(auto f:{outWriter<0>,outWriter<1>})
    RUN(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,171008));
  const unsigned long long zeros[2]={0,0};
  RUN(cudaMemcpyToSymbol(LF_DT_OFF,zeros,sizeof(zeros)));
  unsigned flag=0;
  RUN(cudaMemcpyToSymbol(fl90::LF_FL_PVOVF,&flag,sizeof(flag)));
}
void flagCheck() {
  unsigned flag=1;
  RUN(cudaMemcpyFromSymbol(&flag,fl90::LF_FL_PVOVF,sizeof(flag)));
  REQUIRE(!flag);
}
void wideMap(CUtensorMap* t,const half* x,int k,int n,int box) {
  REQUIRE(!(n%8) && !(k%64) && !(box%8));
  ctl295::map(t,CU_TENSOR_MAP_DATA_TYPE_UINT32,x,k*4,n/8,size_t(k)*16,256,box/8,CU_TENSOR_MAP_SWIZZLE_NONE);
}
template<int arm,class K,class Make>
void mul(cudaStream_t stream,Buffer& x,Weights& W,Buffer& out,K dev,Make create) {
  constexpr bool wp=arm==1||arm==2, xp=arm==2||arm==4;
  const half* w=(wp?W.packed:W.plain).data();
  auto p=create(x.data(),w,out.data());
  if constexpr(wp)wideMap(&p.tmW,w,W.width,W.height,W.height==n0?192:96);
  if constexpr(xp)wideMap(&p.tmX,x.data(),W.width,m,W.height==n0?128:64);
  RUN(ctl295::launch(dev,p,stream,false));
}
template<int arm>
void launch(Batch& t,bool feed,bool includeQ,cudaStream_t stream) {
  constexpr bool a=arm==2||arm==4;
  constexpr auto qk=arm==1?q1:arm==2?q2:arm==4?q4:ctl295::q;
  constexpr auto ok=arm==1?o1:arm==2?o2:arm==4?o4:ctl295::o;
  constexpr auto uk=arm==1?u1:arm==2?u2:arm==4?u4:ctl295::u;
  constexpr auto dk=arm==1?d1:arm==2?d2:arm==4?d4:ctl295::d;
  auto in=[](Input& x)->Buffer& {return a?x.packed:x.plain;};
  if(includeQ) {
    if(feed){
      gaaWriter<int(a)><<<200,160,0,stream>>>(t.A.src.ptr(),in(t.A).ptr());
      RUN(cudaGetLastError());
    }
    mul<arm>(stream,in(t.A),t.WQ,t.YQ,qk,ctl295::Q);
  }
  if(feed){
    outWriter<int(a)><<<dim3(16,8),384,171008,stream>>>(t.B.src.ptr(),in(t.B).ptr());
    RUN(cudaGetLastError());
  }
  mul<arm>(stream,in(t.B),t.WO,t.YO,ok,ctl295::O);
  if(feed){
    gaaWriter<int(a)><<<200,160,0,stream>>>(t.C.src.ptr(),in(t.C).ptr());
    RUN(cudaGetLastError());
  }
  mul<arm>(stream,in(t.C),t.WU,t.YU,uk,ctl295::U);
  mul<arm>(stream,t.YU,t.WD,t.YD,dk,ctl295::D);
}
void dispatch(Batch& t,int arm,bool feed,bool q,cudaStream_t s) {
  switch(arm){
    case 3:case 0: launch<0>(t,feed,q,s);break;
    case 1:launch<1>(t,feed,q,s);break;
    case 2:launch<2>(t,feed,q,s);break;
    case 4:launch<4>(t,feed,q,s);break;
    default:fail(__LINE__,"arm");
  }
}
void parity(Batch& batch,cudaStream_t stream) {
  for(int k=0;k<4;k++){
    batch.init(227+k,k);
    Record ref;
    for(int arm:{0,1,2,4}){
      batch.clear(true,acts(arm),true);
      RUN(cudaDeviceSynchronize());
      dispatch(batch,arm,true,true,stream);
      RUN(cudaStreamSynchronize(stream));
      flagCheck();
      auto obs=batch.observe(acts(arm),true);
      batch.verifyInputs();
      std::printf("DATA k=%d arm=%d Q=%016llx O=%016llx U=%016llx D=%016llx\n",k,arm,
        (unsigned long long)fp(obs[0]),(unsigned long long)fp(obs[1]),
        (unsigned long long)fp(obs[2]),(unsigned long long)fp(obs[3]));
      if(!arm)ref=std::move(obs);
      else for(int z=0;z<4;++z)equal(ref[z],obs[z],k,z,arm);
    }
  }
}


using Gold=std::array<Record,reps>;
void match(Batch* x,const Gold& ref,int arm,bool writers) {
  flagCheck();
  for(int i=0;i<reps;++i) {
    auto y=x[i].observe(acts(arm),i!=0);
    for(int f=0;f<4;++f)equal(ref[i][f],y[f],i,f,arm);
    if(!i) {
      const Vec unused=x[i].YQ.read();
      REQUIRE(std::all_of(unused.begin(),unused.end(),[](Elem x){return x==0xffff;}));
    }
    if(writers) {
      x[i].A.audit(i,0);x[i].B.audit(i,1);x[i].C.audit(i,2);
    }
  }
}
cudaGraphExec_t capture(Batch* x,const Gold& gold,bool pair,int arm,cudaStream_t s){
  cudaGraph_t graph=nullptr;
  RUN(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
  for(int i=0;i<reps;++i)dispatch(x[i],arm,pair,i!=0,s);
  RUN(cudaStreamEndCapture(s,&graph));
  size_t count=0;
  RUN(cudaGraphGetNodes(graph,nullptr,&count));
  REQUIRE(count==95u+71u*pair);
  std::vector<cudaGraphNode_t> nodes(count);
  RUN(cudaGraphGetNodes(graph,nodes.data(),&count));
  REQUIRE(count==nodes.size());
  for(auto node:nodes){
    cudaGraphNodeType kind;
    RUN(cudaGraphNodeGetType(node,&kind));
    REQUIRE(kind==cudaGraphNodeTypeKernel);
  }
  cudaGraphExec_t exec=nullptr;
  RUN(cudaGraphInstantiate(&exec,graph,0));
  RUN(cudaGraphDestroy(graph));
  RUN(cudaGraphUpload(exec,s));
  RUN(cudaStreamSynchronize(s));
  for(int i=0;i<reps;++i)x[i].clear(pair,acts(arm),i!=0);
  RUN(cudaDeviceSynchronize());
  RUN(cudaGraphLaunch(exec,s));
  RUN(cudaStreamSynchronize(s));
  match(x,gold,arm,pair);
  std::printf("GRAPH pair=%d arm=%d nodes=%zu verified=24\n",int(pair),arm,count);
  return exec;
}
void timing(Batch* x,const Gold& gold,bool pair,cudaStream_t s) {
  cudaGraphExec_t exec[4]{};
  for(int i=0;i<4;++i)exec[i]=capture(x,gold,pair,i,s);
  constexpr int orders[][3]={{1,2,3},{3,2,1},{2,3,1},{1,3,2},{3,1,2},{2,1,3}};
  cudaEvent_t a,b;
  RUN(cudaEventCreate(&a));RUN(cudaEventCreate(&b));
  for(int z=0;z<10;++z)for(auto op:exec)RUN(cudaGraphLaunch(op,s));
  RUN(cudaStreamSynchronize(s));
  int last=-1;
  for(int r=0;r<rounds;++r)for(int pos=0;pos<3;++pos) {
    const int test=orders[r%6][pos];
    const bool flip=bool((r&1)^(r/6));
    for(int slot=0;slot<4;++slot) {
      const int use=((slot==1 || slot==2)!=flip) ? test : 0;
      last=use;
      RUN(cudaGraphLaunch(exec[use],s));
      RUN(cudaEventRecord(a,s));
      RUN(cudaGraphLaunch(exec[use],s));
      RUN(cudaEventRecord(b,s));
      RUN(cudaEventSynchronize(b));
      float ms=0;
      RUN(cudaEventElapsedTime(&ms,a,b));
      REQUIRE(ms>0 && ms<1000.f);
      std::printf("TIME pair=%d round=%d pos=%d test=%d slot=%d use=%d ms=%.9f\n",int(pair),r,pos,test,slot,use,ms);
    }
  }
  match(x,gold,last,pair);
  for(int arm:{1,2}) {
    for(int i=0;i<reps;++i)x[i].clear(pair,acts(arm),i!=0);
    RUN(cudaDeviceSynchronize());
    RUN(cudaGraphLaunch(exec[arm],s));
    RUN(cudaStreamSynchronize(s));
    match(x,gold,arm,pair);
  }
  for(auto op:exec)RUN(cudaGraphExecDestroy(op));
  RUN(cudaEventDestroy(a));RUN(cudaEventDestroy(b));
}
} // namespace harness

int main(int argc,char** argv) {
  using namespace harness;
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  REQUIRE(argc==3 && std::strcmp(argv[1],"--graph")==0);
  REQUIRE(!std::strcmp(argv[2],"0")||!std::strcmp(argv[2],"1"));
  const bool flip=argv[2][0]=='1';
  RUN(cudaSetDevice(0));
  cudaDeviceProp prop{};
  RUN(cudaGetDeviceProperties(&prop,0));
  int runtime=0,driver=0;
  RUN(cudaRuntimeGetVersion(&runtime));RUN(cudaDriverGetVersion(&driver));
  std::printf("WIDE n=200 sms=%d l2=%d runtime=%d driver=%d timing=1 rounds=%d reps=%d gpu=%s reversed=%d\n",
      prop.multiProcessorCount,prop.l2CacheSize,runtime,driver,rounds,reps,prop.name,int(flip));
  REQUIRE(prop.major==9 && prop.minor==0 && prop.multiProcessorCount==132);
  setupAll();
  cudaStream_t s{};
  RUN(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
  { Batch tmp; parity(tmp,s); }
  {
    Batch x[reps];
    if(flip) for(auto& t:x)t.exchange();
    Gold gold;
    for(int i=0;i<reps;++i)x[i].init(i,0);
    RUN(cudaDeviceSynchronize());
    for(int i=0;i<reps;++i)dispatch(x[i],0,false,i!=0,s);
    RUN(cudaStreamSynchronize(s));
    flagCheck();
    for(int i=0;i<reps;++i)gold[i]=x[i].observe(false,i!=0);
    timing(x,gold,false,s);
    timing(x,gold,true,s);
    for(auto& t:x)t.verifyInputs();
  }
  RUN(cudaStreamDestroy(s));
  std::printf("PASS wide cases=4 timings=%d\n",rounds*24);
  return 0;
}
