"""Benchmark angular qg metrics across optional NVIDIA backends."""

from __future__ import annotations

import argparse
import json
from typing import Any

from qang.benchmarks.backends import BACKENDS, capability, load_backend


def run_benchmarks(backends: list[str], case: str, shots: int, target: str | None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in backends:
        cap = capability(name)
        if not cap.get("available"):
            results.append({"backend": name, "case": case, "available": False, "error": cap.get("error"), "meta": cap})
            continue
        mod, err = load_backend(name)
        if err:
            results.append({"backend": name, "case": case, "available": False, "error": err, "meta": cap})
            continue
        fn = getattr(mod, "run_angular_case")
        if name in ("custatevec", "cutensornet"):
            res = fn(case=case, shots=shots, target=target, backend=name)
        else:
            res = fn(case=case, shots=shots, target=target)
        results.append(res)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Angular qg benchmarks for optional NVIDIA backends")
    ap.add_argument("--backends", default="auto", help="comma list or auto/cudaq/custatevec/cutensornet")
    ap.add_argument("--case", default="ry_pi_3")
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--target", default=None)
    ap.add_argument("--json", default=None, help="write JSON output to path")
    args = ap.parse_args()

    if args.backends == "auto":
        names = list(BACKENDS)
    else:
        names = [x.strip() for x in args.backends.split(",") if x.strip()]

    results = run_benchmarks(names, args.case, args.shots, args.target)
    payload = {"case": args.case, "shots": args.shots, "results": results}
    print(json.dumps(payload, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # Exit 0 even when unavailable; this is a capability-gated benchmark tool.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
