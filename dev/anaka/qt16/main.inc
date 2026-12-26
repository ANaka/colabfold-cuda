// Synthetic paired CUDA graph screen at one declared size, n=1,000.
#include <array>
#include <cstring>
#include <utility>
#include <vector>
namespace measure {
using qt16host::Fixture;
using Vec = std::vector<uint16_t>;
using Gold = std::array<Vec, 2>;
using Fixtures = std::array<Fixture, 2>;
constexpr int repeats = 16, rounds = 12;
static_assert(Fixture::out_bytes == 7680000);
[[noreturn]] void fail(int line, const char *what) {
    std::fprintf(stderr,"QT16 line %d failed %s\n",line,what);
    std::fflush(nullptr);
    std::exit(2);
}
#define QT_CHECK(expr) do { if (!(expr)) measure::fail(__LINE__,#expr); } while (0)
#define QT_CUDA(expr) QT_CHECK(qt16host::ok((expr),#expr))
unsigned long long fingerprint(const Vec &v) {
    unsigned long long h=14695981039346656037ull;
    for (uint16_t x:v) h=(h^x)*1099511628211ull;
    return h;
}
void poison(Fixtures &f,cudaStream_t s) {
    for (auto &item:f) QT_CHECK(item.reset_output(s));
    QT_CUDA(cudaStreamSynchronize(s));
}
void compare(Fixtures &f,Gold &gold,bool init,int arm,int pre,cudaStream_t s) {
    QT_CUDA(cudaStreamSynchronize(s));
    QT_CHECK(f[0].check_overflow());
    for (int i=0;i<2;++i) {
        Vec y(Fixture::out_bytes / sizeof(uint16_t));
        QT_CUDA(cudaMemcpy(y.data(),f[i].out,Fixture::out_bytes,cudaMemcpyDeviceToHost));
        size_t nonzero=0;
        for (size_t j=0;j<y.size();++j) {
            const bool finite=(y[j]&0x7c00)!=0x7c00;
            if (!finite || (!init && y[j]!=gold[i][j])) {
                std::fprintf(stderr,"FAIL arm=%d pre=%d fixture=%d pos=%zu got=%04x want=%04x\n",
                             arm,pre,i,j,unsigned(y[j]),init?0u:unsigned(gold[i][j]));
                fail(__LINE__,"finite exact outputs");
            }
            nonzero+=bool(y[j]&0x7fff);
        }
        QT_CHECK(nonzero > y.size()/2);
        if (init) gold[i]=std::move(y);
    }
}
void single(Fixtures &f,Gold &gold,cudaStream_t s) {
    QT_CHECK(f[0].clear_overflow(s));
    for(int p=0;p<2;++p) for(int arm=0;arm<2;++arm) {
        poison(f,s);
        for(auto &item:f) QT_CHECK(item.launch(bool(arm),bool(p),s));
        compare(f,gold,!p && !arm,arm,p,s);
        QT_CHECK(fingerprint(gold[0])!=fingerprint(gold[1]));
        std::printf("CHECK pre=%d arm=%d outputs=7680000 gold=%016llx,%016llx\n",
                    p,arm,fingerprint(gold[0]),fingerprint(gold[1]));
    }
    for(auto &item:f) QT_CHECK(item.check_guards());
}
cudaGraphExec_t capture(Fixtures &f,Gold &gold,int arm,int pre,int order,cudaStream_t s) {
    cudaGraph_t graph=nullptr;
    QT_CUDA(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    for(int k=0;k<repeats;++k) QT_CHECK(f[(k&1)^order].launch(arm==1,bool(pre),s));
    QT_CUDA(cudaStreamEndCapture(s,&graph));
    size_t n=0;
    QT_CUDA(cudaGraphGetNodes(graph,nullptr,&n));
    QT_CHECK(n==repeats);
    std::array<cudaGraphNode_t,repeats> nodes{};
    QT_CUDA(cudaGraphGetNodes(graph,nodes.data(),&n));
    for(auto node:nodes) {
        cudaGraphNodeType type;
        QT_CUDA(cudaGraphNodeGetType(node,&type));
        QT_CHECK(type==cudaGraphNodeTypeKernel);
        cudaKernelNodeParams params{};
        QT_CUDA(cudaGraphKernelNodeGetParams(node,&params));
        QT_CHECK(params.blockDim.x==768 && params.gridDim.x==128);
        QT_CHECK(params.blockDim.y==1 && params.blockDim.z==1);
        QT_CHECK(params.gridDim.y==1 && params.gridDim.z==1);
        QT_CHECK(params.sharedMemBytes==unsigned(arm==1 ? tk90::LayQT16::BYTES : tk90::Lay5s2qB8::BYTES));
    }
    cudaGraphExec_t exec=nullptr;
    QT_CUDA(cudaGraphInstantiate(&exec,graph,0));
    QT_CUDA(cudaGraphDestroy(graph));
    QT_CUDA(cudaGraphUpload(exec,s));
    poison(f,s);
    QT_CUDA(cudaGraphLaunch(exec,s));
    compare(f,gold,false,arm,pre,s);
    std::printf("GRAPH pre=%d arm=%d nodes=%zu verified=2\n",pre,arm,n);
    return exec;
}
void run(Fixtures &f,Gold &gold,int pre,int order,cudaStream_t s) {
    QT_CHECK(f[0].clear_overflow(s));
    QT_CUDA(cudaStreamSynchronize(s));
    cudaGraphExec_t exec[3]{};
    for(int k=0;k<3;++k) exec[k]=capture(f,gold,k,pre,order,s);
    cudaEvent_t begin,end;
    QT_CUDA(cudaEventCreate(&begin));
    QT_CUDA(cudaEventCreate(&end));
    for(int j=0;j<10;++j) for(auto e:exec) QT_CUDA(cudaGraphLaunch(e,s));
    QT_CUDA(cudaStreamSynchronize(s));
    int last=-1;
    for(int r=0;r<rounds;++r) {
        for(int idx=0;idx<2;++idx) {
            int test=1+(idx^(r&1));
            bool reverse=bool(((r>>1)^r^(test-1))&1);
            for(int slot=0;slot<4;++slot) {
                int use=((slot==1 || slot==2)!=reverse)?test:0;
                last=use;
                QT_CUDA(cudaGraphLaunch(exec[use],s));
                QT_CUDA(cudaEventRecord(begin,s));
                QT_CUDA(cudaGraphLaunch(exec[use],s));
                QT_CUDA(cudaEventRecord(end,s));
                QT_CUDA(cudaEventSynchronize(end));
                float ms=0;
                QT_CUDA(cudaEventElapsedTime(&ms,begin,end));
                QT_CHECK(ms>0 && ms<1000.f);
                std::printf("TIME pre=%d round=%d test=%d slot=%d use=%d ms=%.9f\n",
                            pre,r,test,slot,use,ms);
            }
        }
    }
    compare(f,gold,false,last,pre,s);
    for(int arm:{0,1,2}) {
        poison(f,s);
        QT_CUDA(cudaGraphLaunch(exec[arm],s));
        compare(f,gold,false,arm,pre,s);
        QT_CUDA(cudaGraphExecDestroy(exec[arm]));
    }
    for(auto &item:f) QT_CHECK(item.check_guards());
    QT_CUDA(cudaEventDestroy(begin));
    QT_CUDA(cudaEventDestroy(end));
    std::printf("POST pre=%d exact=3 inputs=2\n",pre);
}
} // namespace measure

int main(int argc,char **argv) {
    using namespace measure;
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    QT_CHECK(argc==3 && std::strcmp(argv[1],"--graph")==0);
    QT_CHECK(!std::strcmp(argv[2],"0") || !std::strcmp(argv[2],"1"));
    int order=argv[2][0]-'0';
    cudaDeviceProp prop{};
    QT_CUDA(cudaGetDeviceProperties(&prop,0));
    QT_CHECK(prop.major==9 && prop.minor==0 && prop.multiProcessorCount==132);
    QT_CHECK(!std::strcmp(prop.name,"NVIDIA H100 80GB HBM3"));
    int runtime=0,driver=0;
    QT_CUDA(cudaRuntimeGetVersion(&runtime));
    QT_CUDA(cudaDriverGetVersion(&driver));
    std::printf("QT16 n=1000 sms=%d l2=%d runtime=%d driver=%d rounds=%d reps=%d gpu=%s reversed=%d\n",
                prop.multiProcessorCount,prop.l2CacheSize,runtime,driver,rounds,repeats,prop.name,order);
    cudaStream_t s;
    QT_CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Fixtures f;
    Gold gold;
    for(int j=0;j<2;++j) {
        int i=j^order;
        QT_CHECK(f[i].setup(i?Fixture::mask_seed:Fixture::normal_seed));
    }
    single(f,gold,s);
    for(int p=0;p<2;++p) run(f,gold,p^order,order,s);
    for(auto &item:f) QT_CHECK(item.release());
    QT_CUDA(cudaStreamDestroy(s));
    std::printf("PASS qt16 cases=2 timings=%d\n",rounds*16);
    return 0;
}
