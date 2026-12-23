#include <fstream>
#include <chrono>
// Protenix V2, single GPU, eager BF16 trunk. Use only in an isolated build.
// Reference mode removes both coordinate projections but keeps the normal head.
__global__ void pfInit(const float* input, float* pair, const float* lr, int n, int c, size_t count) {
  const size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=count) return;
  const int channels=c/4;
  const int ij=k/channels, u=k%channels;
  const float4* z=reinterpret_cast<const float4*>(lr);
  const float4 a=z[(ij%n)*channels+u], b=z[(n+ij/n)*channels+u];
  const float4 p=pairLd4<__nv_bfloat16>(const_cast<float*>(input),k*4);
  pairSt4<__nv_bfloat16>(pair,k*4,make_float4(
      p.x+(a.x+b.x),p.y+(a.y+b.y),p.z+(a.z+b.z),p.w+(a.w+b.w)));
}

// One block per anchor. Match confidenceTm's global d0 and mask, not chain-pair iPTM.
__global__ void pfRows(const float* terms,const float* mask,const int* asym,int n,double* rows) {
  int i=blockIdx.x;
  double s=0;
  int k=0;
  for(int j=threadIdx.x;j<n;j+=blockDim.x)
    if(mask[i]>0 && mask[j]>0 && asym[i]!=asym[j]) {
      s+=terms[(size_t)i*n+j]; ++k;
    }
  __shared__ double sums[128];
  __shared__ int counts[128];
  const int tid=threadIdx.x;
  sums[tid]=s; counts[tid]=k;
  __syncthreads();
  for(int width=64;width; width/=2) {
    if(tid<width) { sums[tid]+=sums[tid+width]; counts[tid]+=counts[tid+width]; }
    __syncthreads();
  }
  if(!tid) rows[i]=counts[0]?sums[0]/counts[0]:-1.;
}

inline void pfCheck(bool good,const char* msg) {
  if(!good) {fprintf(stderr,"pose-free: %s\n",msg); lfExit(1);}
}

struct PFSelection {
  using Clock=std::chrono::steady_clock;
  std::string dir;
  bool pilot;
  int depth=0,referenceDepth=0;
  double best=-1,referenceBest=-1;
  float *bestPair=nullptr,*bestSingle=nullptr,*lr=nullptr;
  std::vector<char> frames;
  std::vector<double> rowMeans;
  std::vector<float> tmWeights;
  Clock::time_point last;
  std::ofstream log;
  static double elapsed(Clock::time_point start){
    return std::chrono::duration<double>(Clock::now()-start).count();
  }
  PFSelection(const std::string& path,bool verify,Trunk& t):dir(path),pilot(verify) {
    if(dir.empty())return;
    pfCheck(t.native && !sharded(t) && t.p16 && CONF_HALF && t.C%4==0 &&
      t.C==(int)M.meta("confidence.pairChannels") && t.F==(int)M.meta("confidence.targetFeatWidth") &&
      !M.flag("trunk.dialect.parallelPairformer") && !M.flag("trunk.dialect.reembedConfidencePair") &&
      !M.flag("trunk.dialect.confidenceGlobalNorm") && !M.flag("trunk.dialect.structuralTokens") &&
      !hasW("confidence.paeInterLogits"),"unsupported model layout");
    frames=tokenFrameMask(t.n);
    rowMeans.resize(t.n);
    std::vector<float> seqbuf;
    const float* seq=hostSeqMask(t.seqMask,t.n,seqbuf);
    int real=0;
    for(int i=0;i<t.n;i++) real+=seq[i]>0;
    double d=1.24*std::cbrt(std::max(real,19)-15.0)-1.8;
    for(int b=0;b<64;b++){
      float centre=b*.5f+.25f;
      tmWeights.push_back((float)(1./(1.+(double)centre*centre/(d*d))));
    }
    log.open(dir+"/trajectory.csv");
    pfCheck(log.good(),"cannot write score trajectory");
    log.precision(17);
    log<<"pass,iptm,reference,trunk_s,score_s,copy_s\n";
    last=Clock::now();
  }

  double score(Trunk& t){
    const int n=t.n,C=t.C,F=t.F;
    const size_t pairs=(size_t)n*n;
    const std::string P="confidence";
    float* pair=scratch<float>("pf.pair",pairs*C/2);
    if(!lr){ // targetFeat is constant for all passes of this input
      lr=dalloc(2*(size_t)n*C);
      // Reuse native target feature projections. Zeroing coordinates would still inject a bin.
      const auto w=concatColumns(P+".lrTargetFeat~stack",1,{{P+".leftTargetFeatProject",F*C,false},
                                                           {P+".rightTargetFeatProject",F*C,false}});
      const float one=1,zero=0;
      CB(cublasGemmStridedBatchedEx(H,CUBLAS_OP_N,CUBLAS_OP_N,C,n,F,&one,W(w),CUDA_R_32F,C,
         (long long)F*C,t.targetFeat,CUDA_R_32F,F,0,&zero,lr,CUDA_R_32F,C,(long long)n*C,2,
         F32_TF32?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F,
         F32_TF32?CUBLAS_GEMM_DEFAULT_TENSOR_OP:CUBLAS_GEMM_DEFAULT));
    }
    pfInit<<<blocks(pairs*C/4),256,0,STREAM>>>(t.pair,pair,lr,n,C,pairs*C/4);
    foldDualOutputs();
    const bool old=PAIR16;
    PAIR16=true;
    const bool tight=shortPair(pairs,C);
    int k=0;
    for(;M.has(P+".blocks."+std::to_string(k)+".singleChannels");k++)
      pairUpdates<half>(pair,t.pairMask,n,C,P+".blocks."+std::to_string(k),
         M.flag("trunk.dialect.swapTransposedBias"),M.flag("trunk.dialect.triangleMulDivideByLength"),4,tight);
    PAIR16=old;
    pfCheck(k==4,"unexpected confidence stack");
    // Only the pair track contributes to PAE. No PDE, pLDDT, contact or chain-pair heads.
    const size_t rows=std::max<size_t>(1,std::min<size_t>(pairs,CHUNK/C));
    float* wide=scratch<float>("pf.wide",rows*C);
    float* ln=scratch<float>("pf.ln",rows*C);
    float* logits=scratch<float>("pf.logits",rows*64);
    float* tm=scratch<float>("pf.tm",pairs);
    float* weights=scratch<float>("pf.weights",64);
    CK(cudaMemcpyAsync(weights,tmWeights.data(),64*sizeof(float),cudaMemcpyHostToDevice,STREAM));
    for(size_t r=0;r<pairs;r+=rows){
      size_t count=std::min(rows,pairs-r);
      ownRowsK<__nv_bfloat16><<<blocks(count*C),256,0,STREAM>>>(pair,wide,r,count,C);
      const float* x=wide;
      if(hasW("confidence.paeLogitsLnScale")){
        layerNorm2<float,float>(wide,ln,count,C,"confidence.paeLogitsLnScale","confidence.paeLogitsLnOffset");
        x=ln;
      }
      linear<float,float>(x,logits,count,C,64,"confidence.paeLogits");
      expectationK<<<blocks(count),256,0,STREAM>>>(logits,tm+r,nullptr,count,64,weights,0,1.f);
    }
    double* means=scratch<double>("pf.means",n);
    pfRows<<<n,128,0,STREAM>>>(tm,t.seqMask,Idev("batch.asymId"),n,means);
    CK(cudaMemcpyAsync(rowMeans.data(),means,n*sizeof(double),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    double top=-1;
    for(int i=0;i<n;i++)if(frames[i]){
      pfCheck(std::isfinite(rowMeans[i]),"nonfinite row");
      top=std::max(top,rowMeans[i]);
    }
    pfCheck(top>=0 && top<=1,"invalid interchain reduction");
    return familyIptm(top);
  }
  void observe(Trunk& t,int pass){
    CK(cudaStreamSynchronize(STREAM));
    double trunkTime=elapsed(last);
    const size_t pairs=(size_t)t.n*t.n;
    auto start=Clock::now();
    const double value=score(t);
    double scoreTime=elapsed(start);
    start=Clock::now();
    // Strict > retains the earliest checkpoint on an exact tie.
    if(value>best){
      depth=pass+1; best=value;
      if(pass!=9){
        if(!bestPair)bestPair=dalloc(pairs*t.C/2);
        if(!bestSingle)bestSingle=dalloc((size_t)t.n*t.Cs);
        CK(cudaMemcpyAsync(bestPair,t.pair,pairs*t.C*2,cudaMemcpyDeviceToDevice,STREAM));
        CK(cudaMemcpyAsync(bestSingle,t.single,(size_t)t.n*t.Cs*4,cudaMemcpyDeviceToDevice,STREAM));
        CK(cudaStreamSynchronize(STREAM));
      }
    }
    double copyTime=elapsed(start);
    double ref=-1;
    if(pilot){
      const bool was=TRUNK_PAIR16;
      TRUNK_PAIR16=true;
      ref=confidenceHead(t.pair,t.single,t.targetFeat,nullptr,t.seqMask,t.pairMask,t.n,false,{},true).iptm;
      TRUNK_PAIR16=was;
      pfCheck(std::isfinite(ref) && std::abs(ref-value)<=1e-6,"full vs fast pose-free mismatch");
      if(ref>referenceBest){referenceBest=ref;referenceDepth=pass+1;}
      if(pass==9)pfCheck(referenceDepth==depth,"different winning checkpoint");
      releaseScratch({"conf."});
    }
    log<<pass+1<<","<<value<<","<<ref<<","<<trunkTime<<","<<scoreTime<<","<<copyTime<<"\n";
    // PILOT_FIFO
    last=Clock::now();
  }
  void finish(){
    if(dir.empty())return;
    log.close();pfCheck(log.good(),"failed trajectory write");
    CK(cudaFree(lr)); lr=nullptr;
    releaseScratch({"pf."});
    if(depth==10){CK(cudaFree(bestPair)); CK(cudaFree(bestSingle)); bestPair=bestSingle=nullptr;}
  }
};
