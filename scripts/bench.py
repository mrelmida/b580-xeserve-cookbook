#!/usr/bin/env python3
"""
Zero-dependency OpenAI-compatible benchmark runner for Dual Arc B580 + xe-serve.

Measures streaming TTFT, prefill tok/s, decode tok/s, and total wall time across:
  - Short realistic prompts (code, reasoning, prose)
  - Cold vs. Warm 16K prefix-cache hit
  - Exact long-context / long-output sweeps: 4K/1K, 16K/16K, 32K/32K, 64K/512

Examples:
  # Quick realistic sweep (~20s)
  python3 scripts/bench.py --url http://127.0.0.1:8000/v1 --model Qwen4-35B-A3B-XeBit4.3

  # Full suite including 16K/16K, 32K/32K, 64K/512, and 16K prefix-cache hit
  python3 scripts/bench.py --url http://127.0.0.1:8000/v1 --model Qwen4-35B-A3B-XeBit4.3 --suite all

  # Run only 16K/16K and 32K/32K long-run tests
  python3 scripts/bench.py --url http://127.0.0.1:8000/v1 --model Muse-Glimmer-1.5-30B-INT4 --suite long
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional


@dataclass
class BenchResult:
    name: str
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    prefill_tps: float
    decode_tps: float
    total_s: float


def make_code_lines(n_lines: int, seed_tag: str) -> str:
    return "\n".join(
        f"export function {seed_tag}_op_{i:05d}(a: number, b: number): number "
        f"{{ const k = (a * {(i * 17 + 3) % 997} + b * {(i * 31 + 7) % 991}) >>> 0; "
        f"return (k ^ (k >>> {(i % 11) + 1})) + {i}; }}"
        for i in range(max(1, n_lines))
    )


def make_filler_prompt(
    target_tokens: int, instruction: str, toks_per_line: float, seed_tag: str = "bench"
) -> str:
    n_lines = max(1, int((target_tokens - 60) / max(10.0, toks_per_line)))
    body = make_code_lines(n_lines, seed_tag)
    return f"{instruction}\n\n```ts\n{body}\n```"


def calibrate_tokens_per_line(base_url: str, api_key: str, model: str, temperature: float) -> float:
    sample = f"Count lines:\n\n```ts\n{make_code_lines(40, 'cal')}\n```"
    res = run_stream(base_url, api_key, model, "calibrate", sample, 4, temperature)
    if res.prompt_tokens > 60:
        return max(10.0, (res.prompt_tokens - 35) / 40.0)
    return 60.0


def auto_detect_model(base_url: str, api_key: str) -> str:
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url.rstrip('/')}/models", headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models and models[0].get("id"):
            return str(models[0]["id"])
    raise RuntimeError("Could not auto-detect model from /v1/models; pass --model explicitly.")


def run_stream(
    base_url: str,
    api_key: str,
    model: str,
    name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    system: Optional[str] = None,
    ignore_eos: bool = False,
    timeout_s: int = 1800,
) -> BenchResult:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    stream_chunks = 0
    usage = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                event = json.loads(body)
            except json.JSONDecodeError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    stream_chunks += 1

    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    decode_s = max(1e-6, t1 - (t_first if t_first is not None else t0))
    total_s = t1 - t0

    pt = int((usage or {}).get("prompt_tokens") or 0)
    ct = int((usage or {}).get("completion_tokens") or stream_chunks)
    prefill_tps = (pt / max(1e-6, ttft)) if pt > 0 else 0.0
    decode_tps = (max(ct - 1, 1) / decode_s) if ct > 0 else 0.0

    return BenchResult(
        name=name,
        prompt_tokens=pt,
        completion_tokens=ct,
        ttft_s=ttft,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        total_s=total_s,
    )


def print_row(r: BenchResult) -> None:
    print(
        f"  {r.name:<18s} | in={r.prompt_tokens:6d} | out={r.completion_tokens:6d} "
        f"| TTFT={r.ttft_s:6.2f}s | prefill={r.prefill_tps:7.1f} tok/s "
        f"| decode={r.decode_tps:6.1f} tok/s | total={r.total_s:6.1f}s",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Dual Arc B580 xe-serve endpoints.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key")
    parser.add_argument(
        "--suite",
        choices=["quick", "prefix", "long", "all"],
        default="quick",
        help="quick=code/math/prose, prefix=16K cold/warm cache, long=4K/1K + 16K/16K + 32K/32K + 64K/1K, all=everything",
    )
    parser.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (default: 0.6)")
    parser.add_argument("--max-tokens", type=int, default=512, help="Output tokens for quick suite (default: 512)")
    parser.add_argument("--json-out", default="", help="Optional path to save JSON results")
    args = parser.parse_args()

    model = args.model or auto_detect_model(args.url, args.api_key)
    print(f"Endpoint : {args.url}")
    print(f"Model    : {model}")
    print(f"Suite    : {args.suite} (temp={args.temp})")
    print()

    # Short warmup (excluded from table)
    try:
        run_stream(args.url, args.api_key, model, "warmup", "Reply with just: OK", 16, args.temp)
    except urllib.error.URLError as exc:
        print(f"Failed to connect to {args.url}: {exc}", file=sys.stderr)
        return 1

    results: list[BenchResult] = []

    if args.suite in ("quick", "all"):
        quick_cases = [
            (
                "code",
                "Write a complete TypeScript LRU cache with TTL expiration, O(1) doubly linked list, "
                "stats counters, and unit tests. No intro.",
            ),
            (
                "reasoning",
                "Solve step by step and prove uniqueness: find all positive integers n such that "
                "n^2 + 3n + 11 is divisible by n + 1.",
            ),
            (
                "prose",
                "Explain in detail how modern out-of-order CPUs implement branch prediction, "
                "speculative execution, reorder buffers, and cache side channels.",
            ),
        ]
        print("=== Quick Suite (Realistic Code / Reasoning / Prose) ===")
        for name, prompt in quick_cases:
            res = run_stream(args.url, args.api_key, model, name, prompt, args.max_tokens, args.temp)
            results.append(res)
            print_row(res)
        print()

    toks_per_line: Optional[float] = None
    if args.suite in ("prefix", "long", "all"):
        toks_per_line = calibrate_tokens_per_line(args.url, args.api_key, model, args.temp)
        print(f"Calibrated filler density: {toks_per_line:.2f} tokens/line\n")

    if args.suite in ("prefix", "all"):
        print("=== 16K Prefix-Cache Cold vs. Warm Hit ===")
        assert toks_per_line is not None
        sys_prefix = make_filler_prompt(
            16384,
            "You are a senior systems engineer. Reference module follows (keep in memory for follow-ups):",
            toks_per_line,
            seed_tag="pref16",
        )
        r_cold = run_stream(
            args.url, args.api_key, model, "16k_prefix_cold",
            "Summarize what pref16_op_00000 and pref16_op_00050 compute in 3 concise bullets.",
            256, args.temp, system=sys_prefix,
        )
        results.append(r_cold)
        print_row(r_cold)

        r_warm = run_stream(
            args.url, args.api_key, model, "16k_prefix_warm",
            "Write a Go port of pref16_op_00000 with a table-driven test.",
            256, args.temp, system=sys_prefix,
        )
        results.append(r_warm)
        print_row(r_warm)
        print()

    if args.suite in ("long", "all"):
        print("=== Long-Context & Long-Output Suite (ignore_eos=True) ===")
        assert toks_per_line is not None
        long_cases = [
            ("4k_in_1k_out", 4096, 1024, "m4k"),
            ("16k_in_16k_out", 16384, 16384, "m16k"),
            ("32k_in_32k_out", 32768, 32768, "m32k"),
            ("64k_in_1k_out", 65536, 1024, "m64k"),
        ]
        for name, pin, pout, tag in long_cases:
            prompt = make_filler_prompt(
                pin,
                f"Perform an exhaustive line-by-line systems audit and rewrite every function below in Rust, Go, and C++20 (target {pout} tokens):",
                toks_per_line,
                seed_tag=tag,
            )
            res = run_stream(
                args.url, args.api_key, model, name, prompt, pout, args.temp,
                ignore_eos=True, timeout_s=3600,
            )
            results.append(res)
            print_row(res)
        print()

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([r.__dict__ for r in results], f, indent=2)
        print(f"Saved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
