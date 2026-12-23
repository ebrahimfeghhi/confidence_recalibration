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
    // Pilot only: capture the pass-10 trunk state so the host can verify it
    // against the original cached pair/single. Production never writes these.
    if(pilot && pass==9) {
      const size_t bytes=pairs*t.C*2, sc=(size_t)t.n*t.Cs;
      std::vector<unsigned char> pair(bytes);
      std::vector<float> single(sc);
      CK(cudaMemcpy(pair.data(),t.pair,bytes,cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(single.data(),t.single,sc*4,cudaMemcpyDeviceToHost));
      writeWhole(dir+"/pair10.bf16",pair.data(),bytes);
      writeWhole(dir+"/single10.f32",single.data(),sc*4);
    }
    last=Clock::now();
  }
  void finish() {
    if(dir.empty()) return;
    CK(cudaFree(previous)); CK(cudaFree(roles));
    previous=nullptr;roles=nullptr;
  }
};
