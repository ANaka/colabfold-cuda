#include "matrix.inc"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace bench {
[[noreturn]] void fail(const char* what, int line) {
  std::fprintf(stderr, "FAIL line=%d what=%s\n", line, what);
  std::exit(10);
}
#define TEST(x) do { if (!(x)) bench::fail(#x, __LINE__); } while (0)
#define CHECKED(x) do { cudaError_t r_ = (x); if (r_ != cudaSuccess) \
  bench::fail(cudaGetErrorString(r_), __LINE__); } while (0)
constexpr int rows = 200, heads = 4, dim = 32, width = heads*dim;
constexpr int nx = rows*rows*512, ny = rows*rows*width;
constexpr int guard = 512, copies = 4, reps = 32, rounds = 12;
constexpr int roles[] = {0, 33, 30}; // 0 means reference.
using Words = std::vector<uint16_t>;
template<class T>
T* allocate(size_t n) {
  T* buf = nullptr;
  CHECKED(cudaMalloc(&buf,n*sizeof(T)));
  return buf;
}
template<class T>
void fill(T* buf, const void* src, size_t n) {
  CHECKED(cudaMemcpy(buf,src,n*sizeof(T),cudaMemcpyHostToDevice));
}
void reset_flag() {
  unsigned zero = 0;
  CHECKED(cudaMemcpyToSymbol(fl90::LF_FL_PVOVF, &zero, sizeof zero));
}
unsigned read_flag() {
  unsigned flag = 3;
  CHECKED(cudaMemcpyFromSymbol(&flag, fl90::LF_FL_PVOVF, sizeof flag));
  return flag;
}
struct Data {
  half *x = allocate<half>(nx), *b = allocate<half>(4*rows*224);
  float *qb = allocate<float>(128);
  half *out = allocate<half>(ny + 2*guard);
  fl90::Params p{};
  fl90::ThreeMaps maps{};
  void load(const fixture::Sample& s) {
    TEST(s.x.size()==nx && s.bias.size()==size_t(4*rows*s.stride) && s.qbias.size()==width);
    fill(x,s.x.data(),s.x.size());
    fill(b,s.bias.data(),s.bias.size());
    fill(qb,s.qbias.data(),s.qbias.size());
    TEST(fl90::threeParams(p,maps,x,b,s.stride,s.use_bias ? qb : nullptr,s.qpre,out+guard));
  }
  void poison() { CHECKED(cudaMemset(out,0xff,2*(ny+2*guard))); }
  Words take() {
    Words y(ny+2*guard);
    CHECKED(cudaMemcpy(y.data(),out,2*y.size(),cudaMemcpyDeviceToHost));
    for(int i=0;i<guard;++i) TEST(y[i]==0xffffu && y[guard+ny+i]==0xffffu);
    return y;
  }
  void launch(int role, cudaStream_t stream) const {
    if (role==0) fl90::Reference<<<132,640,fl90::RefLayout::BYTES,stream>>>(p);
    else if (role==33) fl90::flashThree<33><<<132,640,fl90::ThreeBytes,stream>>>(p,maps);
    else if (role==30) fl90::flashThree<30><<<120,640,fl90::ThreeBytes,stream>>>(p,maps);
    else fail("bad role",__LINE__);
    CHECKED(cudaGetLastError());
  }
  void destroy() {
    CHECKED(cudaFree(x)); CHECKED(cudaFree(b));
    CHECKED(cudaFree(qb)); CHECKED(cudaFree(out));
  }
};

template<class K> void setup(int role,K func,int bytes) {
  CHECKED(cudaFuncSetAttribute(func,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
  cudaFuncAttributes attr{};
  CHECKED(cudaFuncGetAttributes(&attr,func));
  int blocks=0;
  CHECKED(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,func,640,bytes));
  std::printf("SETUP role=%d regs=%d local=%zu smem=%d occupancy=%d\n",
               role,attr.numRegs,attr.localSizeBytes,bytes,blocks);
  TEST(attr.localSizeBytes==0 && attr.maxThreadsPerBlock>=640 && blocks==1);
}

uint64_t checksum(const Words& y) {
  uint64_t hash=14695981039346656037ull;
  for(int p=guard;p<guard+ny;++p) hash=(hash ^ y[p])*1099511628211ull;
  return hash;
}

void compare(int index, int role, const fixture::Sample& s, const Words& y, const Words& ref) {
  size_t bad[4]{}, invalid=0, oracle=0;
  int first=-1;
  for(int i=0;i<ny;++i) {
    const int row=i/(width*rows), q=(i/width)%rows, c=i%width;
    const uint16_t value=y[guard+i];
    const int want=fixture::expected_word(index,s,row,q,c);
    invalid += (value & 0x7c00u)==0x7c00u;
    oracle += want>=0 && value!=want;
    if (value!=ref[guard+i]) {
      if (first<0) first=i;
      ++bad[2*(row%4==0)+(q>=192)];
    }
  }
  std::printf("WORDS case=%d role=%d fnv=%016llx invalid=%zu oracle=%zu main=%zu tail=%zu dmain=%zu dtail=%zu\n",
    index,role,(unsigned long long)checksum(y),invalid,oracle,bad[0],bad[1],bad[2],bad[3]);
  if(first>=0) std::printf("FIRST offset=%d expected=%04x result=%04x\n",
                           first,unsigned(ref[guard+first]),unsigned(y[guard+first]));
  TEST(first<0 && !invalid && !oracle);
}

Words verify(Data& d, int index, cudaStream_t stream) {
  auto s=fixture::sample(index);
  d.load(s);
  Words ref;
  for(int role: roles) {
    d.poison();
    reset_flag();
    CHECKED(cudaDeviceSynchronize());
    d.launch(role,stream);
    CHECKED(cudaStreamSynchronize(stream));
    const unsigned flag=read_flag();
    std::printf("FLAG case=%d role=%d stride=%d qpre=%d qbias=%d actual=%u want=%d\n",
                index,role,s.stride,int(s.qpre),int(s.use_bias),flag,fixture::expected_flag(index));
    TEST(int(flag)==fixture::expected_flag(index));
    auto y=d.take();
    if (role==0) ref=y;
    compare(index,role,s,y,ref);
  }
  return ref;
}

cudaGraphExec_t build(Data* d, int role, int count, cudaStream_t stream, const Words& ref) {
  cudaGraph_t graph=nullptr;
  CHECKED(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  for(int i=0;i<reps;++i) d[i%count].launch(role,stream);
  CHECKED(cudaStreamEndCapture(stream,&graph));
  size_t n=0;
  CHECKED(cudaGraphGetNodes(graph,nullptr,&n));
  TEST(n==reps);
  cudaGraphNode_t nodes[reps];
  CHECKED(cudaGraphGetNodes(graph,nodes,&n));
  for(auto node:nodes) {
    cudaGraphNodeType kind;
    CHECKED(cudaGraphNodeGetType(node,&kind));
    TEST(kind==cudaGraphNodeTypeKernel);
  }
  cudaGraphExec_t exec=nullptr;
  CHECKED(cudaGraphInstantiate(&exec,graph,0));
  CHECKED(cudaGraphDestroy(graph));
  CHECKED(cudaGraphUpload(exec,stream));
  CHECKED(cudaStreamSynchronize(stream));
  for(int m=0;m<count;++m) d[m].poison();
  reset_flag();
  CHECKED(cudaDeviceSynchronize());
  CHECKED(cudaGraphLaunch(exec,stream));
  CHECKED(cudaStreamSynchronize(stream));
  TEST(read_flag()==0);
  for(int m=0;m<count;++m) TEST(d[m].take()==ref);
  std::printf("GRAPH role=%d count=%d nodes=%zu verified=%d\n",role,count,n,count);
  return exec;
}

void time(Data* d, int count, cudaStream_t stream, const Words& ref) {
  cudaGraphExec_t exec[4]{};
  for(int r=0;r<4;++r) exec[r]=build(d,r==3?0:roles[r],count,stream,ref);
  cudaEvent_t start, end;
  CHECKED(cudaEventCreate(&start));
  CHECKED(cudaEventCreate(&end));
  // Independent reference capture as the same-build comparator. Each of
  // six permutations repeats twice with the opposite order in the quartet.
  constexpr int orders[][3]={{1,2,3},{3,2,1},{2,3,1},{1,3,2},{3,1,2},{2,1,3}};
  for(int i=0;i<16;++i) for(auto op:exec) CHECKED(cudaGraphLaunch(op,stream));
  CHECKED(cudaStreamSynchronize(stream));
  for(int r=0;r<rounds;++r) for(int pos=0;pos<3;++pos) {
    const int other=orders[r%6][pos];
    const bool flip=bool(((r%6)&1) ^ (r/6));
    for(int slot=0;slot<4;++slot) {
      const int use=((slot==1 || slot==2)!=flip) ? other : 0;
      CHECKED(cudaGraphLaunch(exec[use],stream));
      CHECKED(cudaEventRecord(start,stream));
      CHECKED(cudaGraphLaunch(exec[use],stream));
      CHECKED(cudaEventRecord(end,stream));
      CHECKED(cudaEventSynchronize(end));
      float ms=0;
      CHECKED(cudaEventElapsedTime(&ms,start,end));
      TEST(ms>0.f && ms<1000.f);
      std::printf("TIME count=%d round=%d pos=%d pair=%d slot=%d use=%d ms=%.9f\n",
                   count,r,pos,other,slot,use,ms);
    }
  }
  TEST(read_flag()==0);
  for(int m=0;m<count;++m) TEST(d[m].take()==ref);
  for(auto op:exec) CHECKED(cudaGraphExecDestroy(op));
  CHECKED(cudaEventDestroy(start)); CHECKED(cudaEventDestroy(end));
}
} // namespace bench

int main(int argc,char** argv) {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  const bool run=argc==2 && std::strcmp(argv[1],"--graph")==0;
  TEST(run || argc==1);
  CHECKED(cudaSetDevice(0));
  cudaDeviceProp props{};
  CHECKED(cudaGetDeviceProperties(&props,0));
  int runtime,driver;
  CHECKED(cudaRuntimeGetVersion(&runtime));
  CHECKED(cudaDriverGetVersion(&driver));
  std::printf("THREE n=200 sms=%d runtime=%d driver=%d timing=%d rounds=%d reps=%d gpu=%s\n",
    props.multiProcessorCount,runtime,driver,int(run),bench::rounds,bench::reps,props.name);
  TEST(props.major==9 && props.minor==0 && props.multiProcessorCount==132);
  bench::setup(0,fl90::Reference,fl90::RefLayout::BYTES);
  bench::setup(33,fl90::flashThree<33>,fl90::ThreeBytes);
  bench::setup(30,fl90::flashThree<30>,fl90::ThreeBytes);
  cudaStream_t stream;
  CHECKED(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  bench::Data d[bench::copies];
  bench::Words ref;
  for(int index=0;index<fixture::cases;++index) {
    auto out=bench::verify(d[0],index,stream);
    if (index==1) ref=out;
  }
  if(run) {
    auto sample=fixture::sample(1);
    for(auto& item:d) item.load(sample);
    CHECKED(cudaDeviceSynchronize());
    bench::time(d,bench::copies,stream,ref);
    bench::time(d,1,stream,ref);
  }
  CHECKED(cudaStreamDestroy(stream));
  for(auto& item:d) item.destroy();
  std::printf("PASS three cases=%d timings=%d\n",fixture::cases,run?2*bench::rounds*12:0);
  return 0;
}
