
import argparse
import csv
import json
import math
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

REFERENCE = (
    PROJECT_ROOT
    / "training/artifacts/reference_sample.json"
)

RESULTS_DIR = ROOT / "results"


def percentile(values, p):
    """Percentile with linear interpolation."""
    if not values:
        return float("nan")

    values = sorted(values)

    position = (len(values) - 1) * p / 100
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return (
        values[lower] * (1 - weight)
        + values[upper] * weight
    )


def append_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    write_header = (
        not path.exists()
        or path.stat().st_size == 0
    )

    with path.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if write_header:
            writer.writeheader()

        writer.writerows(rows)


def send_request(url, payload, timeout):
    start = time.perf_counter_ns()

    try:
        request = Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        with urlopen(
            request, timeout=timeout
        ) as response:
            status = response.status
            body = json.load(response)

        valid = (
            status == 200
            and isinstance(body.get("output"), list)
            and len(body["output"]) == 10
        )

        success = valid
        error = "" if valid else "Invalid response"

    except HTTPError as exc:
        status = exc.code
        success = False
        error = f"HTTP {exc.code}"

    except (URLError, TimeoutError, OSError) as exc:
        status = 0
        success = False
        error = str(exc)

    except (ValueError, TypeError) as exc:
        status = 0
        success = False
        error = f"Invalid JSON: {exc}"

    elapsed_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return {
        "success": success,
        "status": status,
        "latency_ms": elapsed_ms,
        "error": error
    }


def run_batch(
    url,
    payload,
    workers,
    requests_count,
    timeout
):
    results = []

    start = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:
        futures = [
            executor.submit(
                send_request,
                url,
                payload,
                timeout
            )
            for _ in range(requests_count)
        ]

        for future in as_completed(futures):
            results.append(future.result())

    elapsed = time.perf_counter() - start

    return results, elapsed


def main():
    parser = argparse.ArgumentParser(
        description="InferForge HTTP benchmark"
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/predict"
    )

    parser.add_argument(
        "--requests",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=8
    )

    parser.add_argument(
        "--server-threads",
        type=int,
        required=True,
        help="Server thread count (CSV label)"
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=30
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0
    )

    args = parser.parse_args()

    if (
        args.requests <= 0
        or args.clients <= 0
        or args.server_threads <= 0
        or args.warmup < 0
        or args.timeout <= 0
    ):
        parser.error("Invalid benchmark parameters")

    with REFERENCE.open(
        "r", encoding="utf-8"
    ) as file:
        reference = json.load(file)

    if len(reference["input"]) != 784:
        raise ValueError(
            "MNIST input must contain 784 values"
        )

    payload = json.dumps(
        {
            "model_id": "mnist_mlp",
            "input": reference["input"]
        },
        separators=(",", ":")
    ).encode("utf-8")

    print("\n=== InferForge Benchmark ===")
    print("Server threads:", args.server_threads)
    print("Clients:", args.clients)
    print("Requests:", args.requests)
    print("Payload:", len(payload), "bytes")

    if args.warmup:
        print("\nWarming up...")

        warmup_results, _ = run_batch(
            args.url,
            payload,
            args.clients,
            args.warmup,
            args.timeout
        )

        if not all(
            item["success"] for item in warmup_results
        ):
            raise RuntimeError(
                "Warmup failed: check server and model"
            )

    print("Running benchmark...")

    results, elapsed = run_batch(
        args.url,
        payload,
        args.clients,
        args.requests,
        args.timeout
    )

    successes = [
        item for item in results
        if item["success"]
    ]

    failures = [
        item for item in results
        if not item["success"]
    ]

    latencies = [
        item["latency_ms"]
        for item in successes
    ]

    success_count = len(successes)
    failure_count = len(failures)

    rps = success_count / elapsed
    error_rate = failure_count / len(results) * 100

    avg_ms = (
        sum(latencies) / len(latencies)
        if latencies else float("nan")
    )

    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)

    print("\n=== RESULTS ===")
    print(f"Duration: {elapsed:.3f} s")
    print(f"Successful: {success_count}")
    print(f"Failed: {failure_count}")
    print(f"Error rate: {error_rate:.2f}%")
    print(f"RPS: {rps:.2f}")
    print(f"Average: {avg_ms:.3f} ms")
    print(f"p50: {p50:.3f} ms")
    print(f"p95: {p95:.3f} ms")
    print(f"p99: {p99:.3f} ms")

    if failures:
        print("\nFirst errors:")
        for failure in failures[:5]:
            print(
                failure["status"],
                failure["error"]
            )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    summary = {
        "run_id": run_id,
        "server_threads": args.server_threads,
        "clients": args.clients,
        "requests": args.requests,
        "successful": success_count,
        "failed": failure_count,
        "duration_s": round(elapsed, 6),
        "rps": round(rps, 3),
        "avg_ms": round(avg_ms, 6),
        "p50_ms": round(p50, 6),
        "p95_ms": round(p95, 6),
        "p99_ms": round(p99, 6)
    }

    append_csv(
        RESULTS_DIR / "summary.csv",
        list(summary.keys()),
        [summary]
    )

    raw_rows = [
        {
            "run_id": run_id,
            "server_threads": args.server_threads,
            "clients": args.clients,
            **result
        }
        for result in results
    ]

    append_csv(
        RESULTS_DIR / "requests.csv",
        list(raw_rows[0].keys()),
        raw_rows
    )

    print("\nSaved:")
    print(RESULTS_DIR / "summary.csv")
    print(RESULTS_DIR / "requests.csv")

    if failure_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
