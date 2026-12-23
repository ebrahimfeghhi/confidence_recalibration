"""Instrument the original pose-only CUDA backend for fixed-depth replay (#47).

Same diagnostic instrumentation as #46, with the stopping policy removed: there
is no probe, no agreement check and no early-stop branch, so every seed runs to
the configured last pass. Builds into its own tree; the #46 build is untouched.
"""
from pathlib import Path
import argparse
import shutil
import tempfile
import ast

PASSES=15
PILOT_PASSES=10

def replace(s, old, new):
    assert s.count(old)==1, old[:120]
    return s.replace(old,new,1)

def build(source,destination):
    if not __debug__:
        raise RuntimeError("Do not disable patch guards")
    source=source.resolve(strict=True)
    if source.name!="backend" or source.parent.name!="train_pose15":
        raise ValueError("Expected fold_preflight/train_pose15/backend")
    if destination.exists() or destination.is_symlink() or source in destination.resolve().parents:
        raise ValueError("Destination must be a fresh separate tree")
    origin=source/"af3/src"
    for name in ("af3.cu","sampler.cuh"):
        if (origin/name).resolve()!=source/"af3/src"/name:
            raise ValueError("Refuse symlinked patch targets")
    # Replay the exact #46 substitutions on two files in scratch before any build.
    base=source.parent.parent/"training_ready/issue46-adaptive"
    verify_base(source,base)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage=Path(tmp)/"backend"
        shutil.copytree(source,stage,symlinks=True)
        modify(stage)
        stage.rename(destination)

def verify_base(source,base):
    # Only apply literal replacement pairs. Never execute the deployed patch.
    tree=ast.parse((base/"patch46.py").read_text())
    build=next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="build")
    name=None
    files={}
    for line in build.body:
        if not isinstance(line,ast.Assign): continue
        lhs=ast.unparse(line.targets[0]); expr=line.value
        if lhs=="p":
            name=ast.literal_eval(expr.right)
            if name not in ("af3/src/af3.cu","af3/src/sampler.cuh"): raise ValueError(name)
            files[name]=(source/name).read_text()
        if lhs!="s" or not isinstance(expr,ast.Call): continue
        fn=ast.unparse(expr.func)
        if fn=="p.read_text": continue
        if fn=="replace":
            files[name]=replace(files[name],*(ast.literal_eval(x) for x in expr.args[1:]))
        elif fn=="s.replace":
            files[name]=files[name].replace(*(ast.literal_eval(x) for x in expr.args))
        else: raise ValueError(fn)
    if len(files)!=2: raise ValueError("unexpected #46 patch layout")
    for name,text in files.items():
        if text.encode()!=(base/"backend"/name).read_bytes():
            raise ValueError("#46 replay mismatch: "+name)

def modify(destination):
    p=destination/'af3/src/af3.cu'
    s=p.read_text()
    s=replace(s,'#include <future>','#include <future>\n#include <thread>\n#include <fcntl.h>\n#include <unistd.h>\n#include <sys/stat.h>\n#include <cerrno>')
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
    if (destination/'af3/src/fixed47.cuh').is_symlink():
        raise ValueError('symlinked header')
    shutil.copyfile(Path(__file__).with_name('fixed47.cuh'),destination/'af3/src/fixed47.cuh')
    # The pristine tree ships prebuilt binaries. Remove them with the arch stamp so
    # this directory can never hold an unpatched executable run47.py would launch.
    for stale in ('cf-af3.arch','cf-af3','cf-af2','cf-ef2'):
        (destination/stale).unlink(missing_ok=True)
    # No probe or stopping-policy code may survive into the #47 backend.
    text=(destination/'af3/src/af3.cu').read_text()+(destination/'af3/src/fixed47.cuh').read_text()
    # Check protocol-specific markers. Ordinary English comments can contain 'probe'.
    for banned in ('adaptive46','--adaptive-dir','--adaptive-pilot','probe(','.decision','stop_reason','pair10.bf16','single10.f32'):
        assert banned not in text.lower().replace('adaptiveavgpool',''), banned

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    a=parser.parse_args();build(a.source,a.destination)
