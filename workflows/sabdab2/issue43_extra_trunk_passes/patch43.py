"""Instrument an isolated copy of the pose-only CUDA backend at pass 10.

The read-only host copy does not widen, free, or otherwise mutate the live pair.
"""
from pathlib import Path
import shutil,sys

source=Path(sys.argv[1]);dest=Path(sys.argv[2]);assert not dest.exists();shutil.copytree(source,dest)
p=dest/'af3/src/af3.cu';s=p.read_text();old='''    auto afterPass = [&](int pass) {
      if (!tapContacts) return;'''
new='''    auto afterPass = [&](int pass) {
      const char* prefix = std::getenv("ISSUE43_PREFIX_DIR");
      if (prefix && pass == 9) {
        CK(cudaStreamSynchronize(STREAM));
        const size_t pc = (size_t)t.n * t.n * t.C;
        const size_t sc = (size_t)t.n * t.Cs;
        const size_t bytes = pc * (t.p16 ? 2 : 4);
        std::vector<unsigned char> pairHost(bytes);
        CK(cudaMemcpy(pairHost.data(), t.pair, bytes, cudaMemcpyDeviceToHost));
        writeWhole(std::string(prefix) + (t.p16 ? "/pair10.bf16" : "/pair10.f32"), pairHost.data(), bytes);
        std::vector<float> singleHost(sc);
        CK(cudaMemcpy(singleHost.data(), t.single, sc*sizeof(float), cudaMemcpyDeviceToHost));
        writeWhole(std::string(prefix) + "/single10.f32", singleHost.data(), sc*sizeof(float));
        printf("issue43: captured read-only trunk state at pass %d\\n", pass+1);
        fflush(stdout);
        if (std::getenv("ISSUE43_TRUNK_ONLY")) std::exit(0);
      }
      if (!tapContacts) return;'''
assert s.count(old)==1;s=s.replace(old,new);p.write_text(s)
