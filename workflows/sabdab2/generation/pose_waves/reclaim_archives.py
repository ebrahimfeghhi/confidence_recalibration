"""Release clean filesystem cache for inactive trunk archives owned by this account."""
import ctypes
import mmap
import os
from pathlib import Path
import sys

cache = Path(sys.argv[1]).resolve(strict=True)
if cache.name != "fold_preflight":
    raise ValueError("Expected the release fold_preflight directory")
uid = os.getuid()
memory = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/memory.current")
libc = ctypes.CDLL(None, use_errno=True)
libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
page = mmap.PAGESIZE


def open_archives():
    active = set()
    for p in Path("/proc").glob("[0-9]*/fd"):
        try:
            if p.stat().st_uid != uid:
                continue
            for link in p.iterdir():
                try:
                    path = os.readlink(link)
                except FileNotFoundError:
                    continue
                if path.startswith(str(cache) + "/"):
                    active.add(path)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return active


def resident(file, size):
    with mmap.mmap(file, size, access=mmap.ACCESS_COPY) as mapped:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapped))
        pages = (size + page - 1) // page
        out = (ctypes.c_ubyte * pages)()
        if libc.mincore(ptr, size, out) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(v & 1 for v in out) * page


before = int(memory.read_text())
target = 150_000_000_000
evicted = scanned = 0
active = open_archives()
# Only immutable completed archive payloads. Leave current spool and model files alone.
paths = list((cache/"train_generation/cache").glob("*/poses.tar.zst"))
paths.extend((cache/"train_pose15/poses").glob("*.tar.zst"))
paths.extend((cache/"train_generation/cache").glob("*/trunk.npz.shuffle.zst"))
import time
for path in sorted(paths):
    if int(memory.read_text()) <= target:
        break
    scanned += 1
    if scanned % 200 == 0:
        active |= open_archives()
    if str(path) in active or path.is_symlink():
        continue
    with path.open("rb") as stream:
        meta = os.fstat(stream.fileno())
        if meta.st_uid != uid or not meta.st_size or time.time() - meta.st_mtime < 300:
            continue
        present = resident(stream.fileno(), meta.st_size)
        if present:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            evicted += present
    if scanned % 500 == 0:
        print(f"Scanned {scanned} archives. Cache hint {evicted/1e9:.1f} GB. "
              f"Charged memory {int(memory.read_text())/1e9:.1f} GB", flush=True)
after = int(memory.read_text())
print(f"Charged memory {before/1e9:.1f} → {after/1e9:.1f} GB. "
      f"Inspected {scanned} inactive files and requested eviction of {evicted/1e9:.1f} GB of resident pages.")
