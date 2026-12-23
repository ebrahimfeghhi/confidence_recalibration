// Only included by af3.cu after the ordinary trunk and sampler declarations.
// Fixed-depth instrumentation for #47: per-pass diagnostics only. There is no
// probe, no agreement check and no early-stop branch -- every seed runs to the
// configured last pass. The live trunk's pair and single are read-only.
__global__ void fixedEntropy47(const float* logits, const int* role, const float* mask,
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

struct Fixed47 {
  std::string dir;
  bool pilot;
  float* previous=nullptr;
  int* roles=nullptr;
  std::chrono::steady_clock::time_point last;
  using Clock=std::chrono::steady_clock;
  static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
  }
  Fixed47(const std::string& path,bool fixedPilot,Trunk& t):
      dir(path),pilot(fixedPilot),last(Clock::now()) {
    if(dir.empty()) return;
    // Protenix's native MSA path always executes eagerly, never with a live recycle graph.
    if (!t.native || sharded(t) || !t.p16) {fprintf(stderr,"unsupported fixed trunk path\n");lfExit(1);}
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
    // Same kernel, accumulation and denominator as native distogramChange(t,pass),
    // and identical to the #46 diagnostic so the two runs stay comparable.
    double* change=scratch<double>("disto.change",1);
    CK(cudaMemsetAsync(change,0,sizeof(double),STREAM));
    distogramChangeK<<<blocks(pairs),256,0,STREAM>>>(logits,previous,change,pairs,bins,pass==0);
    double* sums=scratch<double>("fixed.entropy",2);
    CK(cudaMemsetAsync(sums,0,2*sizeof(double),STREAM));
    fixedEntropy47<<<blocks(pairs),256,0,STREAM>>>(logits,roles,t.pairMask,t.n,bins,sums);
    double sum, host[2];
    CK(cudaMemcpyAsync(&sum,change,sizeof(double),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaMemcpyAsync(host,sums,2*sizeof(double),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if(!std::isfinite(sum)||!std::isfinite(host[0])||host[1]<=0) lfExit(1);
    releaseScratch({"disto.","fixed.entropy"});
    {
      std::ofstream out(dir+"/diagnostics.csv",std::ios::app);
      out.precision(17);
      out<<pass+1<<","<<trunk_s<<","<<seconds(start)<<","<<host[0]/host[1]<<",";
      if(pass>0) out<<sqrt(sum/pairs);
      out<<","<<host[1]<<"\n";
    }
    // Pilot only. The host consumes a bounded stream; no file fallback.
    if(pilot && pass==9) {
      const std::string path=dir+"/verify.fifo";
      int fd=::open(path.c_str(),O_WRONLY|O_NONBLOCK|O_NOFOLLOW);
      struct stat st{};
      if(fd<0 || ::fstat(fd,&st)!=0 || !S_ISFIFO(st.st_mode) ||
         ::fcntl(fd,F_SETFL,0)<0) lfExit(1);
      std::vector<unsigned char> buf(1U<<20);
      auto streamBytes=[&](const void* ptr,size_t bytes){
        const auto* src=static_cast<const unsigned char*>(ptr);
        while(bytes){
          size_t count=bytes<buf.size()?bytes:buf.size();
          CK(cudaMemcpy(buf.data(),src,count,cudaMemcpyDeviceToHost));
          for(size_t off=0;off<count;){
            ssize_t n=::write(fd,buf.data()+off,count-off);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) lfExit(1);
            off+=static_cast<size_t>(n);
          }
          bytes-=count;
          src+=count;
        }
      };
      streamBytes(t.pair,pairs*t.C*2);
      streamBytes(t.single,(size_t)t.n*t.Cs*4);
      if(::close(fd)!=0) lfExit(1);
    }
    last=Clock::now();
  }
  void finish() {
    if(dir.empty()) return;
    CK(cudaFree(previous)); CK(cudaFree(roles));
    previous=nullptr;roles=nullptr;
  }
};
