"""Instrument the original pose-only CUDA backend for an incremental, reference-free stopping policy."""
from pathlib import Path
import argparse
import shutil

def replace(s, old, new):
    assert s.count(old)==1, old[:120]
    return s.replace(old,new,1)

def build(source,destination):
    assert not destination.exists()
    shutil.copytree(source,destination,symlinks=True)
    p=destination/'af3/src/af3.cu'
    s=p.read_text()
    s=replace(s,'#include <future>','#include <future>\n#include <thread>\n#include "adaptive46.cuh"')
    # header is included after CUDA types/functions have been defined below instead.
    s=s.replace('#include "adaptive46.cuh"\n','')
    s=replace(s,'#include "profile.cuh"','#include "profile.cuh"\n#include "adaptive46.cuh"')
    s=replace(s,'  std::string serveDir;','  std::string adaptiveDir; bool adaptivePilot=false;\n  std::string serveDir;')
    s=replace(s,'    else if (!strncmp(argv[i], "--serve=", 8))','    else if (!strncmp(argv[i], "--adaptive-dir=", 15)) adaptiveDir = argv[i]+15;\n    else if (!strcmp(argv[i], "--adaptive-pilot")) adaptivePilot=true;\n    else if (!strncmp(argv[i], "--serve=", 8))')
    s=replace(s,'  if ((saveTrainingInputs || poseScoresOnly)', '''  if (!adaptiveDir.empty() && (family != "protenix2" || !fast || seedList.size()!=1 || !poseScoresOnly ||
       mg::WORLD != 1 || samples!=5 || steps!=200 || recycleTolerance!=0 || recycles!=(adaptivePilot?9:19))) {
    fprintf(stderr,"invalid adaptive protocol configuration\\n"); return 1;
  }
  if ((saveTrainingInputs || poseScoresOnly)''')
    s=replace(s,'    auto afterPass = [&](int pass) {', '''    Adaptive46 adaptive(adaptiveDir,adaptivePilot,t,diffusion);
    auto afterPass = [&](int pass) {
      if (!adaptiveDir.empty()) adaptive.observe(t,pass);''')
    s=replace(s,'      if (recycleTolerance <= 0 || pass == lastPass) return false;', '''      if (!adaptiveDir.empty()) {
        if (adaptive.stop || pass==lastPass) { passesRun=pass+1; return true; }
        return false;
      }
      if (recycleTolerance <= 0 || pass == lastPass) return false;''')
    s=replace(s,'    if (trunkGraph) CK(cudaGraphExecDestroy(trunkGraph));','    adaptive.finish();\n    if (trunkGraph) CK(cudaGraphExecDestroy(trunkGraph));')
    s=replace(s,'      framesDir.clear();','      framesDir.clear(); adaptiveDir.clear(); adaptivePilot=false;')
    s=replace(s,'        if (!f.compare(0, 6, "--out=")) out = f.substr(6);','''        if (!f.compare(0, 6, "--out=")) out = f.substr(6);
        else if (!f.compare(0, 15, "--adaptive-dir=")) adaptiveDir=f.substr(15);
        else if (f=="--adaptive-pilot") adaptivePilot=true;''')
    # Write raw global iPTM separately so the displayed four decimals do not lose precision.
    p.write_text(s)
    p=destination/'af3/src/sampler.cuh'
    s=p.read_text()
    s=replace(s,'    if (std::isfinite(iptm)) fprintf(f, "  \\"iptm\\": %.2f,\\n", iptm);','''    if (std::isfinite(iptm)) {
      fprintf(f, "  \\"iptm\\": %.4f,\\n", iptm);
      fprintf(f, "  \\"iptm_raw\\": %.17g,\\n", iptm);
    }''')
    p.write_text(s)
    shutil.copyfile(Path(__file__).with_name('adaptive46.cuh'),destination/'af3/src/adaptive46.cuh')
    (destination/'cf-af3.arch').unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    a=parser.parse_args();build(a.source,a.destination)
