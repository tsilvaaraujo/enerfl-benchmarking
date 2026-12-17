import argparse
import signal
import socket
import sys
import time

from enerfl.energy import (
    AUTOMATIC_BACKENDS,
    AlreadyRecording,
    EnergyRecorder,
    MachineLock,
    select_sources,
)


def _backend_name(source) -> str:
    return type(source).__module__.rsplit(".", 1)[-1]


def _summary(sources) -> str:
    counts: dict[tuple[str, str], int] = {}
    for source in sources:
        key = (source.domain.name.lower(), _backend_name(source))
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(
        f"{domain} x{count} via {backend}"
        for (domain, backend), count in sorted(counts.items())
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--host", default=socket.gethostname())
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    sources = select_sources(AUTOMATIC_BACKENDS)
    labels = sorted(
        f"{source.domain.name.lower()}:{source.device} ({_backend_name(source)})"
        for source in sources
    )
    print(f"[energy_recorder] host={args.host} sources={labels}", flush=True)
    print(f"[energy_recorder] host={args.host} summary: {_summary(sources)}", flush=True)
    if not sources:
        print("[energy_recorder] no energy sources discovered, exiting", flush=True)
        return 0

    recorder = EnergyRecorder(
        sources,
        args.out_dir,
        host=args.host,
        interval_s=args.interval,
        lock=MachineLock(),
    )

    stop = {"requested": False}

    def _handle(_signum, _frame) -> None:
        stop["requested"] = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    try:
        recorder.start()
    except AlreadyRecording as exc:
        print(f"[energy_recorder] {exc}", flush=True)
        return 0

    print(f"[energy_recorder] recording to {recorder.path}", flush=True)
    while not stop["requested"]:
        time.sleep(0.5)

    recorder.stop()
    print(
        f"[energy_recorder] stopped, wrote {recorder.path} and {recorder.meta_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
