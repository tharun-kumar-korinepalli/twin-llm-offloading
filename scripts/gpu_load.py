import signal
import sys
import time

import torch

SIZE = 8192


def main():
    state = {"run": False, "stop": False}
    signal.signal(signal.SIGUSR1, lambda *_: state.update(run=True))
    signal.signal(signal.SIGUSR2, lambda *_: state.update(run=False))
    signal.signal(signal.SIGTERM, lambda *_: state.update(stop=True))
    a = torch.randn(SIZE, SIZE, device="cuda", dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device="cuda", dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    print("ready", flush=True)
    while not state["stop"]:
        if state["run"]:
            torch.matmul(a, b, out=c)
            torch.cuda.synchronize()
        else:
            time.sleep(0.05)
    sys.exit(0)


if __name__ == "__main__":
    main()
