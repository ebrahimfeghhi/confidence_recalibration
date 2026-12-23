#include <fstream>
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

// Rows are directed. Only the anchor needs a frame. Keep every other chain
// (including heavy/light pairs) and the global d0 used by confidenceTm.
template<class Emit>
constexpr void pfVisitPairs(int n,const float* seq,const int* asym,const char* frame,Emit emit) {
  for(int i=0;i<n;++i) {
    if(!frame[i] || !(seq[i]>0)) continue;
    for(int j=0;j<n;++j)
      if(seq[j]>0 && asym[i]!=asym[j]) emit(i,j);
  }
}

// PF_INDEXED_NORM

// The no-LayerNorm variant still needs the identical row selection.
__global__ void pfGather(const __nv_bfloat16* pair,const int* ids,float* out,size_t count,int C) {
  const size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(k<count) out[k]=__bfloat162float(pair[(size_t)ids[k/C]*C+k%C]);
}

// One CTA per anchor. TM terms are nonnegative. Their FP64 bit patterns
// sort in numeric order, so a single atomic max per anchor suffices.
__global__ void pfRows(const float* terms,const int* offsets,unsigned long long* top) {
  const int i=blockIdx.x, begin=offsets[i], end=offsets[i+1];
  if(begin==end) return;
  double s=0;
  for(size_t j=(size_t)begin+threadIdx.x;j<(size_t)end;j+=blockDim.x) s+=terms[j];
  __shared__ double sums[128];
  const int tid=threadIdx.x;
  sums[tid]=s;
  __syncthreads();
  for(int width=64;width; width/=2) {
    if(tid<width) sums[tid]+=sums[tid+width];
    __syncthreads();
  }
  if(!tid) {
    const double mean=sums[0]/(end-begin);
    // Propagate invalid values even when another row has a valid maximum.
    const double checked=(mean>=0 && mean<=1) ? mean : 2.0;
    atomicMax(top,(unsigned long long)__double_as_longlong(checked));
  }
}

inline void pfCheck(bool good,const char* msg) {
  if(!good) {fprintf(stderr,"pose-free: %s\n",msg); lfExit(1);}
}

// Shipped Protenix V2 only. Bit k marks a zero residual in confidence block k.
// Same order as pairUpdates. GridRow/Col are starting/ending node attention.
struct PFUpdate { PairUpdate op; unsigned skip; const char* label; };
constexpr PFUpdate pfUpdates[] = {
  {PairUpdate::TriOut,     0b0001, "tri.out"},
  {PairUpdate::TriIn,      0b0001, "tri.in"},
  {PairUpdate::GridRow,    0b0111, "grid.row"},
  {PairUpdate::GridCol,    0b1111, "grid.col"},
  {PairUpdate::Transition, 0b0010, "transition"},
};

// Pilot only. Compare BF16 values, allowing +0 and -0 but rejecting NaNs.
__global__ void pfCheckUpdate(const __nv_bfloat16* before, const __nv_bfloat16* after,
                              size_t count, unsigned* changed, unsigned bit) {
  size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count && __bfloat162float(before[i])!=__bfloat162float(after[i]))
    atomicOr(changed,bit);
}

inline void pfPairStack(float* pair, const float* mask, int n, int C, float* probe) {
  const size_t elements=(size_t)n*n*C;
  const bool tight=shortPair((size_t)n*n,C);
  const bool swap=M.flag("trunk.dialect.swapTransposedBias");
  const bool divide=M.flag("trunk.dialect.triangleMulDivideByLength");
  unsigned* changed=probe ? scratch<unsigned>("pf.changed",1) : nullptr;
  if(probe) CK(cudaMemsetAsync(changed,0,sizeof(unsigned),STREAM));
  for(int k=0;k<4;++k){
    const std::string prefix="confidence.blocks."+std::to_string(k);
    for(int j=0;j<5;++j){
      const auto& u=pfUpdates[j];
      if(!(u.skip & (1u<<k))){
        runPairUpdate<half>(u.op,pair,mask,n,C,prefix,swap,divide,4);
        stage(u.label);
      } else if(probe){
        // The CUDA bundle is quantized. Check each omitted op independently
        // on its real input without modifying the fast path's pair tensor.
        CK(cudaMemcpyAsync(probe,pair,elements*sizeof(__nv_bfloat16),cudaMemcpyDeviceToDevice,STREAM));
        runPairUpdate<half>(u.op,probe,mask,n,C,prefix,swap,divide,4);
        pfCheckUpdate<<<blocks(elements),256,0,STREAM>>>(
            reinterpret_cast<const __nv_bfloat16*>(pair),reinterpret_cast<const __nv_bfloat16*>(probe),
            elements,changed,1u<<(5*k+j));
      }
      if(tight){
        if(u.op==PairUpdate::TriIn) releaseScratch({"tri.","trib."});
        if(u.op==PairUpdate::GridCol) releaseScratch({"grid."});
        if(u.op==PairUpdate::Transition) releaseScratch({"tr."});
      }
    }
  }
  if(probe){
    unsigned failures=0;
    CK(cudaMemcpyAsync(&failures,changed,sizeof(failures),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    for(int i=0;i<20;++i) if(failures & (1u<<i))
      fprintf(stderr,"pose-free: block %d %s changed the pair\n",i/5,pfUpdates[i%5].label);
    pfCheck(!failures,"expected zero residual failed CUDA verification");
  }
}

struct PFSelection {
  // Record phase boundaries on the same stream as the work. The host only
  // needs to wait for the scalar score, not for trunk or winner-copy timing.
  struct Pass {
    cudaEvent_t start,trunkEnd,scoreEnd,copyEnd;
    double value=-1,ref=-1;
    bool copied=false;
  } trace[10];
  std::string dir;
  bool pilot;
  int depth=0,referenceDepth=0;
  double best=-1,referenceBest=-1;
  float *bestPair=nullptr,*bestSingle=nullptr,*lr=nullptr;
  int* layout=nullptr;  // n+1 offsets, then flattened (anchor, partner) indices
  size_t eligible=0;
  float* weights=nullptr;
  std::ofstream log;
  static double seconds(cudaEvent_t a,cudaEvent_t b){
    float ms=0;
    CK(cudaEventElapsedTime(&ms,a,b));
    return ms*.001;
  }
  PFSelection(const std::string& path,bool verify,Trunk& t):dir(path),pilot(verify) {
    if(dir.empty())return;
    pfCheck(t.native && !sharded(t) && t.p16 && CONF_HALF && t.C%4==0 &&
      t.C==(int)M.meta("confidence.pairChannels") && t.F==(int)M.meta("confidence.targetFeatWidth") &&
      !M.flag("trunk.dialect.parallelPairformer") && !M.flag("trunk.dialect.reembedConfidencePair") &&
      !M.flag("trunk.dialect.confidenceGlobalNorm") && !M.flag("trunk.dialect.structuralTokens") &&
      !hasW("confidence.paeInterLogits"),"unsupported model layout");
    int nb=0;
    while(M.has("confidence.blocks."+std::to_string(nb)+".singleChannels")) ++nb;
    pfCheck(nb==4,"unexpected confidence stack");
    const auto frames=tokenFrameMask(t.n);
    std::vector<float> seqbuf;
    const float* seq=hostSeqMask(t.seqMask,t.n,seqbuf);
    pfCheck(t.n>0 && (size_t)t.n*t.n<=2147483647u,"pair indices overflow");
    std::vector<int> plan(t.n+1,0);
    plan.reserve((size_t)t.n*t.n+t.n+1);
    pfVisitPairs(t.n,seq,M.i("batch.asymId"),frames.data(),[&](int i,int j){
      ++plan[i+1];
      plan.push_back(i*t.n+j);
    });
    for(int i=0;i<t.n;++i) plan[i+1]+=plan[i];
    eligible=plan[t.n];
    pfCheck(eligible>0,"no valid interchain anchors");
    layout=dallocT<int>(plan.size());
    CK(cudaMemcpyAsync(layout,plan.data(),plan.size()*sizeof(int),cudaMemcpyHostToDevice,STREAM));
    int real=0;
    for(int i=0;i<t.n;i++) real+=seq[i]>0;
    double d=1.24*std::cbrt(std::max(real,19)-15.0)-1.8;
    float tmWeights[64];
    for(int b=0;b<64;b++){
      float centre=b*.5f+.25f;
      tmWeights[b]=(float)(1./(1.+(double)centre*centre/(d*d)));
    }
    lr=dalloc(2*(size_t)t.n*t.C+64);
    weights=lr+2*(size_t)t.n*t.C;
    CK(cudaMemcpyAsync(weights,tmWeights,sizeof(tmWeights),cudaMemcpyHostToDevice,STREAM));
    log.open(dir+"/trajectory.csv");
    pfCheck(log.good(),"cannot write score trajectory");
    log.precision(17);
    log<<"pass,iptm,reference,trunk_s,score_s,copy_s\n";
    for(auto& p:trace){
      CK(cudaEventCreate(&p.start)); CK(cudaEventCreate(&p.trunkEnd));
      CK(cudaEventCreate(&p.scoreEnd)); CK(cudaEventCreate(&p.copyEnd));
    }
    CK(cudaStreamSynchronize(STREAM)); // release the two host upload buffers
    CK(cudaEventRecord(trace[0].start,STREAM));
  }

  double score(Trunk& t,cudaEvent_t end){
    const int n=t.n,C=t.C,F=t.F;
    const size_t pairs=(size_t)n*n;
    const std::string P="confidence";
    float* pair=scratch<float>("pf.pair",pairs*C/2);
    if(depth==0){ // targetFeat is constant for all passes of this input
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
    // On the first pilot pass the winner buffer is still empty. Reuse it
    // for the probes before observe() stores the first winning trunk.
    const bool verify=pilot && depth==0;
    if(verify) bestPair=dalloc(pairs*C/2);
    pfPairStack(pair,t.pairMask,n,C,verify ? bestPair : nullptr);
    PAIR16=old;
    // Only the pair track contributes to PAE. No PDE, pLDDT, contact or chain-pair heads.
    const size_t rows=std::max<size_t>(1,std::min<size_t>(eligible,CHUNK/C));
    const bool normalize=hasW("confidence.paeLogitsLnScale");
    float* x=scratch<float>("pf.readout",rows*C);
    float* logits=scratch<float>("pf.logits",rows*64);
    float* tm=scratch<float>("pf.tm",eligible);
    const int* ids=layout+n+1;
    const auto* z=reinterpret_cast<const __nv_bfloat16*>(pair);
    const float* scale=normalize ? W("confidence.paeLogitsLnScale") : nullptr;
    const float* offset=normalize ? W("confidence.paeLogitsLnOffset") : nullptr;
    for(size_t r=0;r<eligible;r+=rows){
      size_t count=std::min(rows,eligible-r);
      if(normalize)
        pfIndexedNorm<__nv_bfloat16,float>(z,x,count,C,scale,offset,ids+r);
      else
        pfGather<<<blocks(count*C),256,0,STREAM>>>(z,ids+r,x,count*C,C);
      linear<float,float>(x,logits,count,C,64,"confidence.paeLogits");
      expectationK<<<blocks(count),256,0,STREAM>>>(logits,tm+r,nullptr,count,64,weights,0,1.f);
    }
    auto* maximum=scratch<unsigned long long>("pf.maximum",1);
    CK(cudaMemsetAsync(maximum,0,sizeof(*maximum),STREAM));
    pfRows<<<n,128,0,STREAM>>>(tm,layout,maximum);
    double top=-1;
    CK(cudaMemcpyAsync(&top,maximum,sizeof(top),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaEventRecord(end,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    pfCheck(top>=0 && top<=1,"invalid interchain reduction");
    return familyIptm(top);
  }
  void observe(Trunk& t,int pass){
    pfCheck(pass>=0 && pass<10,"unexpected pass");
    auto& sample=trace[pass];
    CK(cudaEventRecord(sample.trunkEnd,STREAM));
    const size_t pairs=(size_t)t.n*t.n;
    const double value=sample.value=score(t,sample.scoreEnd);
    // Strict > retains the earliest checkpoint on an exact tie.
    if(value>best){
      depth=pass+1; best=value;
      if(pass!=9){
        if(!bestPair)bestPair=dalloc(pairs*t.C/2);
        if(!bestSingle)bestSingle=dalloc((size_t)t.n*t.Cs);
        CK(cudaMemcpyAsync(bestPair,t.pair,pairs*t.C*2,cudaMemcpyDeviceToDevice,STREAM));
        CK(cudaMemcpyAsync(bestSingle,t.single,(size_t)t.n*t.Cs*4,cudaMemcpyDeviceToDevice,STREAM));
        CK(cudaEventRecord(sample.copyEnd,STREAM));
        sample.copied=true;
      }
    }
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
    sample.ref=ref;
    // PILOT_FIFO
    if(pass<9) CK(cudaEventRecord(trace[pass+1].start,STREAM));
  }
  void finish(){
    if(dir.empty())return;
    // The tenth score has synchronized the stream. Pass ten never copies.
    for(int i=0;i<10;++i){
      auto& p=trace[i];
      pfCheck(p.value>=0,"incomplete pass trace");
      log<<i+1<<","<<p.value<<","<<p.ref<<","<<seconds(p.start,p.trunkEnd)<<","
         <<seconds(p.trunkEnd,p.scoreEnd)<<","<<(p.copied?seconds(p.scoreEnd,p.copyEnd):0.)<<"\n";
      CK(cudaEventDestroy(p.start)); CK(cudaEventDestroy(p.trunkEnd));
      CK(cudaEventDestroy(p.scoreEnd)); CK(cudaEventDestroy(p.copyEnd));
    }
    log.close();pfCheck(log.good(),"failed trajectory write");
    CK(cudaFree(layout)); layout=nullptr;
    CK(cudaFree(lr)); lr=weights=nullptr;
    releaseScratch({"pf."});
    // Pass 10 never overwrites the best of 1..9. A pilot always replays
    // that earlier state, even when production would share the final decode.
    if(depth==10 && !pilot){CK(cudaFree(bestPair)); CK(cudaFree(bestSingle)); bestPair=bestSingle=nullptr;}
  }
};
