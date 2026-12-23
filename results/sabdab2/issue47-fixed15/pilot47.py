"""Read pilot bytes through a FIFO, retain only a SHA-256 digest."""
import hashlib
import os
from contextlib import contextmanager

@contextmanager
def pilot_stream(folder, enabled):
    if not enabled:
        yield None
        return
    path = folder/'verify.fifo'
    os.mkfifo(path, 0o600)
    try:
        with open(path,'rb', buffering=0, opener=lambda p, flags: os.open(p,flags|os.O_NONBLOCK)) as pipe:
            h = hashlib.sha256()
            def drain():
                while True:
                    data = pipe.read(1024*1024)
                    if not data:
                        return h.hexdigest()
                    h.update(data)
                    drain.bytes_read += len(data)
            # A mismatch must distinguish a truncated or mislaid stream from a
            # numerically different trunk; the bytes themselves are never kept.
            drain.bytes_read = 0
            yield drain
    finally:
        path.unlink(missing_ok=True)

def raw_hash(streams):
    """Given original uncompressed pair and single byte streams, in that order."""
    h = hashlib.sha256()
    for stream in streams:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()
