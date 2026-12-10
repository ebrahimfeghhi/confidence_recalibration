"""Hold GPU memory on one card so other users' jobs do not take it.

WHY A SCRIPT AND NOT A TYPED-IN SNIPPET. The holder that sat on card 4 for nine days was launched
as `python -` from stdin, so its command line was literally "python -": nothing recorded what it
was, which card it meant to hold, or how to stop it. Three hours were spent identifying an
orphan of the same shape on card 7. This records all three.

HOW TO RELEASE IT: touch the marker this prints, e.g.
    touch extra_training/training/runs/HOLD_STOP_card7
The holder checks every 30 s and exits cleanly. Killing it by explicit PID also works; never by
pattern -- `pkill -f` matches the shell running it.

THE FOOTPRINT IS LARGER THAN --mb. A CUDA context costs a few hundred MB before any tensor is
allocated, so nvidia-smi will report roughly --mb plus that. The number printed at startup is the
measured total, not the request.
"""
import argparse
import os
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", type=int, required=True, help="physical card index to hold")
    ap.add_argument("--mb", type=int, default=500, help="tensor megabytes to allocate")
    ap.add_argument("--marker", default="", help="override the default HOLD_STOP file under the generation directory")
    ap.add_argument("--poll", type=int, default=30)
    a = ap.parse_args()

    release = os.path.expanduser(os.environ.get("SABDAB2_RELEASE",
        "~/confidence_recalibration/extra_training/SAbDab2_v0.3.0"))
    marker = a.marker or os.path.join(release, "fold_preflight/train_generation", f"HOLD_STOP_card{a.card}")
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    if os.path.exists(marker):
        raise SystemExit(f"STOP: the stop marker {marker} already exists, so this holder would "
                         f"exit at once. Remove it first if you want to hold card {a.card}.")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.card)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(f"STOP: no CUDA device visible for card {a.card}")
    # ONE allocation, kept referenced for the process's life.
    buf = torch.empty(int(a.mb) * 1024 * 1024 // 4, dtype=torch.float32, device="cuda:0")
    buf.fill_(0)
    torch.cuda.synchronize()
    total = torch.cuda.memory_reserved(0) / (1024 ** 2)
    print(f"holding card {a.card}: pid {os.getpid()}, requested {a.mb} MB, "
          f"torch reserves {total:.0f} MB (plus the CUDA context)", flush=True)
    print(f"release with: touch {marker}", flush=True)
    while not os.path.exists(marker):
        time.sleep(a.poll)
    print(f"marker {marker} appeared; releasing card {a.card}", flush=True)


if __name__ == "__main__":
    main()
