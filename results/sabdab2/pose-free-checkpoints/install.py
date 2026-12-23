"""Generate an isolated #47-derived CUDA backend for the 10-pass experiment."""
from pathlib import Path
import argparse, importlib.util, tempfile

HERE=Path(__file__).resolve().parent
def once(text, old, new):
    if text.count(old)!=1: raise ValueError(f'Expected one match: {old}')
    return text.replace(old,new,1)

def reference_head(s):
    # Add an explicit validation-only switch, leaving all normal calls unchanged.
    start=s.index("inline ConfidenceOut confidenceHead(")
    end=s.index("  if (hasW(P + \".inputSingleNormScale\"))",start)
    h=s[start:end]
    h=once(h,'trunkPairRead = {})','trunkPairRead = {}, bool pfReference = false)')
    h=once(h,'  confidenceBinK<<<','  if(pfReference) { CK(cudaMemsetAsync(binOf, 0xff, pairs*sizeof(int), STREAM)); }\n  else confidenceBinK<<<')
    term='Wopt(P + ".distanceFeatProject")'
    if h.count(term)!=2:raise ValueError('unexpected projection layout')
    h=h.replace(term,'(pfReference ? nullptr : '+term+')')
    return s[:start]+h+s[end:]

def indexed_norm(pairtrack):
    """Specialize the site's native LayerNorm, changing only the input row address."""
    start=pairtrack.index('template <class TI, class TO, int C_CONST = 0>\n__global__ void __launch_bounds__')
    end=pairtrack.index('template <class TI, class TO>\nvoid layerNorm(',start)
    code=pairtrack[start:end]
    if code.count('layerNormK<')!=6 or code.count('in, out, rows,')!=6:
        raise ValueError('review changed LayerNorm dispatch')
    code=once(code,'launchLayerNorm(', 'pfIndexedNorm(').replace('layerNormK','pfIndexedNormK')
    code=once(code,'const float* __restrict__ offset) {',
              'const float* __restrict__ offset, const int* ids) {')
    code=once(code,'const float* offset) {','const float* offset, const int* ids) {')
    code=once(code,'in + row * C_CONST;', 'in + (size_t)ids[row] * C_CONST;')
    code=once(code,'in + row * C;', 'in + (size_t)ids[row] * C;')
    if code.count(', scale, offset);')!=6:
        raise ValueError('review changed LayerNorm arguments')
    return code.replace(', scale, offset);', ', scale, offset, ids);')

def inject(src):
    for name in ('confidence.cuh','af3.cu','fixed47.cuh','checkpoint.cuh','trunk.cuh','pairtrack.cuh'):
        if (src/name).is_symlink():raise ValueError('refuse symlink '+name)
    trunk=(src/'trunk.cuh').read_text()
    if 'pairUpdates<T>(pair, pairMask, n, C, B, swap, divide, 4,' not in trunk:
        raise ValueError('review changed pairformer')
    # The fast path uses the individual, serial pair kernels from trunk.cuh.
    # A change in attention orientation would invalidate the dead-op mapping.
    dispatch=trunk[trunk.index('void runPairUpdate('):trunk.index('void parallelPairUpdates(')]
    for op,suffix in [('TriOut','.triangleMultiplicationOutgoing", true, divide'),
                      ('TriIn','.triangleMultiplicationIncoming", false, divide'),
                      ('GridRow','.pairAttention1", false, swap'),
                      ('GridCol','.pairAttention2", true, swap'),
                      ('Transition','.pairTransition"')]:
        cases=[line for line in dispatch.splitlines() if 'case PairUpdate::'+op+':' in line]
        if len(cases)!=1 or suffix not in cases[0]:
            raise ValueError('review changed CUDA pair update: '+op)
    header=(HERE/'checkpoint.cuh').read_text()
    header=once(header,'// PF_INDEXED_NORM',indexed_norm((src/'pairtrack.cuh').read_text()))
    old=(src/'fixed47.cuh').read_text()
    fifo=old[old.index('    if(pilot && pass==9)'):old.index('    last=Clock::now();',old.index('    if(pilot && pass==9)'))]
    (src/'checkpoint.cuh').write_text(once(header,'    // PILOT_FIFO',fifo))
    conf=src/'confidence.cuh'
    conf.write_text(reference_head(conf.read_text()))
    cu=src/'af3.cu'
    s=once(cu.read_text(),'#include "fixed47.cuh"','#include "checkpoint.cuh"')
    s=once(s,'Fixed47 fixedDepth(fixedDir,fixedPilot,t);','''PFSelection fixedDepth(fixedDir,fixedPilot,t);
    if(!fixedDir.empty()) pfCheck(family=="protenix2" && mg::WORLD==1 &&
        lastPass==9 && G==1 && framesDir.empty() && !saveEmbeddings &&
        !saveDistogram && seedList.size()==1 && samples==5 && steps==200 && recycleTolerance==0,
        "requires single-GPU Protenix V2, one seed, five samples, 200 steps, ten passes");''')
    # Leave all native per-pose scoring and sampling in place. Process final first.
    anchor='    memReport("trunk: passes done");'
    s=once(s,anchor,anchor+'''
    const std::string pfOriginalOutput=out;
    const bool pfSecond=!fixedDir.empty() && (fixedPilot || fixedDepth.depth!=10);
    for(int arm=0;arm<=(pfSecond?1:0);++arm){
      if(arm){
        CK(cudaStreamSynchronize(STREAM));
        pfCheck(t.pair && fixedDepth.bestPair && fixedDepth.bestSingle,"missing winning state");
        CK(cudaFree(t.pair));
        t.pair=fixedDepth.bestPair; fixedDepth.bestPair=nullptr;
        t.p16=true;
        CK(cudaMemcpyAsync(t.single,fixedDepth.bestSingle,(size_t)t.n*t.Cs*4,cudaMemcpyDeviceToDevice,STREAM));
        CK(cudaFree(fixedDepth.bestSingle)); fixedDepth.bestSingle=nullptr;
        ++MEM_GEN;
        out=fixedDir+"/best/pose.cif";
        bestScore=-1e30; best=0; bestSeed=seedList[0];
        bestSS=StructureScores{false,0.0}; conf=ConfidenceOut{};
        x.clear(); bestContact.clear(); ranking.clear();
        foldStart=clock(); f0=foldStart; diffMs=confMs=trunkMs=0;
        ROOM_ANSWERED.clear();
      }''')
    s=once(s,'\n    CHIRALITY = Chirality{};', '''\n    CHIRALITY = Chirality{};
    } // paired decode
    out=pfOriginalOutput;''')
    cu.write_text(s)

def build(source,dest,previous):
    if not __debug__ or dest.exists() or dest.is_symlink():raise ValueError('fresh destination required')
    spec=importlib.util.spec_from_file_location('patch47',previous/'patch47.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.PASSES=10
    if source.resolve() in dest.resolve().parents:raise ValueError('destination inside CUDA source')
    with tempfile.TemporaryDirectory(dir=dest.parent) as root:
        stage=Path(root)/'build'
        m.build(source,stage)
        inject(stage/'af3/src')
        stage.rename(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--previous',type=Path,default=HERE.parent/'issue47-fixed15')
    a=p.parse_args()
    build(a.source,a.destination,a.previous)
