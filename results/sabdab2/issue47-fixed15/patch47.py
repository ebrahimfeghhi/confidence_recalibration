"""Instrument the original pose-only CUDA backend for fixed-depth replay (#47).

Same diagnostic instrumentation as #46, with the stopping policy removed: there
is no probe, no agreement check and no early-stop branch, so every seed runs to
the configured last pass. Builds into its own tree; the #46 build is untouched.
"""
from pathlib import Path
import argparse
import shutil

PASSES=15
PILOT_PASSES=10

def replace(s, old, new):
    assert s.count(old)==1, old[:120]
    return s.replace(old,new,1)

def build(source,destination):
    assert not destination.exists()
    shutil.copytree(source,destination,symlinks=True)
    p=destination/'af3/src/af3.cu'
    s=p.read_text()
    s=replace(s,'#include <future>','#include <future>\n#include <thread>')
    s=replace(s,'#include "profile.cuh"','#include "profile.cuh"\n#include "fixed47.cuh"')
    s=replace(s,'  std::string serveDir;','  std::string fixedDir; bool fixedPilot=false;\n  std::string serveDir;')
    s=replace(s,'    else if (!strncmp(argv[i], "--serve=", 8))','    else if (!strncmp(argv[i], "--fixed-dir=", 12)) fixedDir = argv[i]+12;\n    else if (!strcmp(argv[i], "--fixed-pilot")) fixedPilot=true;\n    else if (!strncmp(argv[i], "--serve=", 8))')
    # Refuse any configuration that is not the exact #47 protocol.
    s=replace(s,'  if ((saveTrainingInputs || poseScoresOnly)', f'''  if (!fixedDir.empty() && (family != "protenix2" || !fast || seedList.size()!=1 || !poseScoresOnly ||
       mg::WORLD != 1 || samples!=5 || steps!=200 || recycleTolerance!=0 ||
       recycles!=(fixedPilot?{PILOT_PASSES-1}:{PASSES-1}))) {{
    fprintf(stderr,"invalid fixed-depth protocol configuration\\n"); return 1;
  }}
  if ((saveTrainingInputs || poseScoresOnly)''')
    s=replace(s,'    auto afterPass = [&](int pass) {', '''    Fixed47 fixedDepth(fixedDir,fixedPilot,t);
    auto afterPass = [&](int pass) {
      if (!fixedDir.empty()) fixedDepth.observe(t,pass);''')
    # Fixed depth: the only exit is the configured last pass. No policy can shorten it.
    s=replace(s,'      if (recycleTolerance <= 0 || pass == lastPass) return false;', '''      if (!fixedDir.empty()) {
        if (pass==lastPass) { passesRun=pass+1; return true; }
        return false;
      }
      if (recycleTolerance <= 0 || pass == lastPass) return false;''')
    s=replace(s,'    if (trunkGraph) CK(cudaGraphExecDestroy(trunkGraph));','    fixedDepth.finish();\n    if (trunkGraph) CK(cudaGraphExecDestroy(trunkGraph));')
    s=replace(s,'      framesDir.clear();','      framesDir.clear(); fixedDir.clear(); fixedPilot=false;')
    s=replace(s,'        if (!f.compare(0, 6, "--out=")) out = f.substr(6);','''        if (!f.compare(0, 6, "--out=")) out = f.substr(6);
        else if (!f.compare(0, 12, "--fixed-dir=")) fixedDir=f.substr(12);
        else if (f=="--fixed-pilot") fixedPilot=true;''')
    p.write_text(s)
    # Write raw global iPTM separately so the displayed four decimals do not lose
    # precision, exactly as in #46. Two-decimal ranking is applied on the host.
    p=destination/'af3/src/sampler.cuh'
    s=p.read_text()
    s=replace(s,'    if (std::isfinite(iptm)) fprintf(f, "  \\"iptm\\": %.2f,\\n", iptm);','''    if (std::isfinite(iptm)) {
      fprintf(f, "  \\"iptm\\": %.4f,\\n", iptm);
      fprintf(f, "  \\"iptm_raw\\": %.17g,\\n", iptm);
    }''')
    p.write_text(s)
    shutil.copyfile(Path(__file__).with_name('fixed47.cuh'),destination/'af3/src/fixed47.cuh')
    (destination/'cf-af3.arch').unlink(missing_ok=True)
    # No probe or stopping-policy code may survive into the #47 backend.
    text=(destination/'af3/src/af3.cu').read_text()+(destination/'af3/src/fixed47.cuh').read_text()
    for banned in ('adaptive','probe','.decision','stop_reason'):
        assert banned not in text.lower().replace('adaptiveavgpool',''), banned

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    a=parser.parse_args();build(a.source,a.destination)
