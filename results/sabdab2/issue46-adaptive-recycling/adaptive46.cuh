// Only included by af3.cu after the ordinary trunk and sampler declarations.
// Independent diagnostic scratch; the live trunk's pair and single are read-only.
__global__ void adaptiveEntropy46(const float* logits, const int* role, const float* mask,
                                  int n, int bins, double* sums) {
  const size_t ij=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if (ij>=(size_t)n*n) return;
  const int i=ij/n,j=ij%n;
  if (i>=j || !mask[ij] || role[i]==role[j]) return;
  const float* row=logits+ij*bins;
  float mx=-INFINITY;
  for(int b=0;b<bins;++b) mx=fmaxf(mx,row[b]);
  double sum=0, weighted=0;
  for(int b=0;b<bins;++b) {
    double x=(double)row[b]-mx, w=exp(x);
    sum+=w; weighted+=w*x;
  }
  atomicAdd(sums,log(sum)-weighted/sum);
  atomicAdd(sums+1,1.0);
}

struct Adaptive46 {
  std::string dir;
  bool pilot, stop=false;
  float* previous=nullptr;
  int* roles=nullptr;
  DiffusionOptions options;
  std::chrono::steady_clock::time_point last;
  using Clock=std::chrono::steady_clock;
  static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
  }
  Adaptive46(const std::string& path,bool fixed,Trunk& t,const DiffusionOptions& opt):
      dir(path),pilot(fixed),options(opt),last(Clock::now()) {
    if(dir.empty()) return;
    // Protenix's native MSA path always executes eagerly, never with a live recycle graph.
    if (!t.native || sharded(t) || !t.p16) {fprintf(stderr,"unsupported adaptive trunk path\n");lfExit(1);}
    std::ifstream in(dir+"/roles.txt");
    std::map<int,int> byChain;
    int a,b;
    while(in>>a>>b) {if(b!=0 && b!=1) lfExit(1); byChain[a]=b;}
    const int* asym=M.i("batch.asymId");
    std::vector<int> host(t.n);
    for(int i=0;i<t.n;++i) {if(!byChain.count(asym[i])) lfExit(1);host[i]=byChain.at(asym[i]);}
    roles=dallocT<int>(t.n);
    CK(cudaMemcpy(roles,host.data(),t.n*sizeof(int),cudaMemcpyHostToDevice));
    previous=dalloc((size_t)t.n*t.n);
    last=Clock::now();
  }
  void observe(Trunk& t,int pass) {
    CK(cudaStreamSynchronize(STREAM));
    double trunk_s=seconds(last);
    auto start=Clock::now();
    const size_t pairs=(size_t)t.n*t.n;
    const int bins=(int)M.meta("trunk.distogram.bins");
    float* logits=scratch<float>("disto.logits",pairs*bins);
    distogram(t,logits);
    // Same kernel, accumulation and denominator as native distogramChange(t,pass).
    double* change=scratch<double>("disto.change",1);
    CK(cudaMemsetAsync(change,0,sizeof(double),STREAM));
    distogramChangeK<<<blocks(pairs),256,0,STREAM>>>(logits,previous,change,pairs,bins,pass==0);
    double* sums=scratch<double>("adaptive.entropy",2);
    CK(cudaMemsetAsync(sums,0,2*sizeof(double),STREAM));
    adaptiveEntropy46<<<blocks(pairs),256,0,STREAM>>>(logits,roles,t.pairMask,t.n,bins,sums);
    double sum, host[2];
    CK(cudaMemcpyAsync(&sum,change,sizeof(double),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaMemcpyAsync(host,sums,2*sizeof(double),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if(!std::isfinite(sum)||!std::isfinite(host[0])||host[1]<=0) lfExit(1);
    releaseScratch({"disto.","adaptive.entropy"});
    {
      std::ofstream out(dir+"/diagnostics.csv",std::ios::app);
      out.precision(17);
      out<<pass+1<<","<<trunk_s<<","<<seconds(start)<<","<<host[0]/host[1]<<",";
      if(pass>0) out<<sqrt(sum/pairs);
      out<<","<<host[1]<<"\n";
    }
    if((pass+1)%2==0 && pass+1<=18) probe(t,pass+1);
    // Capture after all probes at fixed depth, as in #43.
    if(pilot && pass==9) {
      const size_t bytes=pairs*t.C*2, sc=(size_t)t.n*t.Cs;
      std::vector<unsigned char> pair(bytes);
      std::vector<float> single(sc);
      CK(cudaMemcpy(pair.data(),t.pair,bytes,cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(single.data(),t.single,sc*4,cudaMemcpyDeviceToHost));
      writeWhole(dir+"/pair10.bf16",pair.data(),bytes);
      writeWhole(dir+"/single10.f32",single.data(),sc*4);
    }
    if(pass==19) stop=true;
    last=Clock::now();
  }
  void probe(Trunk& t,int pass) {
    auto start=Clock::now();
    // The native trunk only owns dalloc/poolAlloc arrays and uses eager passes. Its
    // scratch is disposable exactly as after the last pass. Keep the pair bf16,
    // allocate a temporary widened copy, and restore phase and lever choices.
    auto trunkLevers=LEVERS;
    auto trunkRoom=ROOM_ANSWERED;
    auto trunkAsked=SCRATCH_ASKED;
    const auto oldPhase=MEM_PHASE;
    const bool oldDirect=SCRATCH_DIRECT;
    const size_t oldFloor=LEVER_FLOOR;
    const int oldNS=NS;
    const bool oldPair16=TRUNK_PAIR16;
    releaseScratch();releaseConcatCopies();
    LEVERS.clear();ROOM_ANSWERED.clear();SCRATCH_ASKED.clear();
    MEM_PHASE="diffusion";SCRATCH_DIRECT=false;LEVER_FLOOR=0;TRUNK_PAIR16=false;
    const size_t pc=(size_t)t.n*t.n*t.C;
    float* wide=poolAlloc(pc);
    fromBf16K<<<blocks((pc&3)==0?(pc>>2):pc),256,0,STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(t.pair),wide,pc);
    DiffusionFold df=prepareDiffusion(t.single,wide,t.targetFeat,t.seqMask,t.n,false);
    releaseScratch({"dt.pn","dt.flat","enc.tpln","enc.tp","enc.h1","enc.h2"});
    releaseConcatCopies();
    NS=5;
    std::vector<uint64_t> seeds;
    // Separate high-bit domain from final sampleSeed(seed, sample), constant at all checks.
    for(int k=0;k<5;++k) seeds.push_back(sampleSeed(t.drawSeed+(1ULL<<63),k));
    const int dense=(int)M.meta("batch.dense");
    std::vector<float> mask(M.f("batch.predDenseAtomMask"),M.f("batch.predDenseAtomMask")+(size_t)t.n*dense);
    auto xs=sample(20,seeds,mask,[&](const float* noisy,float tHat,const float* dLevel){
      return (const float*)denoiseStep(df,noisy,tHat,dLevel);
    },0.8,1.0,1.003,1.5,[&](const std::vector<float>& levels){precomputeConditioning(df,levels);},options);
    CK(cudaDeviceSynchronize());
    if(df.graph) CK(cudaGraphExecDestroy(df.graph));
    df.preSingle=df.preSnProj=nullptr;
    releaseScratch();releaseConcatCopies();CK(cudaFreeAsync(wide,STREAM));
    CHIRALITY=Chirality{}; DCACHE.ready=false;
    NS=oldNS;TRUNK_PAIR16=oldPair16;MEM_PHASE=oldPhase;SCRATCH_DIRECT=oldDirect;LEVER_FLOOR=oldFloor;
    LEVERS=std::move(trunkLevers);ROOM_ANSWERED=std::move(trunkRoom);SCRATCH_ASKED=std::move(trunkAsked);
    CK(cudaStreamSynchronize(STREAM));
    const size_t per=mask.size()*3;
    if(xs.size()!=5*per) lfExit(1);
    const std::string prefix=dir+"/probe"+std::to_string(pass);
    for(int k=0;k<5;++k) {
      std::vector<float> pose(xs.begin()+k*per,xs.begin()+(k+1)*per);
      writeStructure(prefix+"-"+std::to_string(k)+".cif",pose,nullptr);
    }
    {std::ofstream ready(prefix+".ready");ready.precision(17);ready<<seconds(start)<<"\n";}
    auto waiting=Clock::now();
    const std::string response=prefix+".decision";
    for(;;) {
      std::ifstream in(response);
      int decision=-1;
      if(in>>decision) {
        if(decision!=0 && decision!=1) lfExit(1);
        if(!pilot) stop=decision==1;
        std::ofstream timing(prefix+".wait");timing.precision(17);timing<<seconds(waiting)<<"\n";
        break;
      }
      if(seconds(waiting)>300) {fprintf(stderr,"adaptive CPU response timed out\n");lfExit(1);}
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
  void finish() {
    if(dir.empty()) return;
    CK(cudaFree(previous)); CK(cudaFree(roles));
    previous=nullptr;roles=nullptr;
  }
};
