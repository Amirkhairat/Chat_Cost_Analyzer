#!/usr/bin/env python3
"""
chat_cost_analyzer.py
---------------------
Calls the Chat Completion API and automatically analyses tokens & cost.

Features
  * Pre-call token ESTIMATE (tiktoken) vs. ACTUAL usage reported by the API
  * Cost per request (input, cached input, output) from a pricing table
  * Running session summary (totals, averages, latency, most expensive call)
  * CSV log of every request for later analysis in Excel
  * Works with any OpenAI-compatible endpoint (set --base-url)

Setup
  pip install openai tiktoken
  export OPENAI_API_KEY="sk-..."        (Windows: set OPENAI_API_KEY=sk-...)

Usage
  python chat_cost_analyzer.py --prompt "Explain SDN in 3 lines"
  python chat_cost_analyzer.py --prompt "Q1" --prompt "Q2" --model gpt-4o-mini
  python chat_cost_analyzer.py --interactive
  python chat_cost_analyzer.py --file prompts.txt        # one prompt per line

NOTE: Prices change. Verify them on your provider's pricing page and edit
PRICING below (or pass --pricing my_prices.json).
"""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime

try:
    from openai import OpenAI
except ImportError:
    sys.exit("Missing dependency: pip install openai")

try:
    import tiktoken
except ImportError:
    tiktoken = None  # falls back to a rough chars/4 estimate

# --------------------------------------------------------------------------
# Pricing: USD per 1,000,000 tokens.  (input, cached_input, output)
# Edit/verify these values. Unknown models fall back to DEFAULT_PRICE.
# --------------------------------------------------------------------------
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-4o":      {"input": 2.50, "cached_input": 1.25,  "output": 10.00},
    "gpt-4.1":     {"input": 2.00, "cached_input": 0.50,  "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "output": 1.60},
}
DEFAULT_PRICE = {"input": 1.00, "cached_input": 0.50, "output": 3.00}


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class CallRecord:
    timestamp: str
    model: str
    est_prompt_tokens: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    input_cost: float
    output_cost: float
    total_cost: float
    latency_s: float


# --------------------------------------------------------------------------
# Token & cost helpers
# --------------------------------------------------------------------------
def estimate_tokens(messages, model):
    """Estimate prompt tokens before sending (approximate for chat format)."""
    if tiktoken is None:
        chars = sum(len(m["content"]) for m in messages)
        return max(1, chars // 4)
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    total = 0
    for m in messages:
        total += 4  # per-message overhead
        total += len(enc.encode(m["content"]))
        total += len(enc.encode(m["role"]))
    return total + 2  # reply priming


def get_price(model, pricing):
    """Exact match first, then longest prefix match (e.g. gpt-4o-2024-08-06)."""
    if model in pricing:
        return pricing[model]
    matches = [k for k in pricing if model.startswith(k)]
    if matches:
        return pricing[max(matches, key=len)]
    print(f"[warn] No price for '{model}', using DEFAULT_PRICE.", file=sys.stderr)
    return DEFAULT_PRICE


def compute_cost(usage, model, pricing):
    """Return (input_cost, output_cost, total_cost, cached, reasoning)."""
    price = get_price(model, pricing)
    prompt = usage.prompt_tokens or 0
    completion = usage.completion_tokens or 0

    details = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    cdetails = getattr(usage, "completion_tokens_details", None)
    reasoning = (getattr(cdetails, "reasoning_tokens", 0) or 0) if cdetails else 0

    uncached = max(prompt - cached, 0)
    input_cost = (uncached * price["input"] + cached * price["cached_input"]) / 1e6
    # reasoning tokens are already included in completion_tokens and billed as output
    output_cost = completion * price["output"] / 1e6
    return input_cost, output_cost, input_cost + output_cost, cached, reasoning


# --------------------------------------------------------------------------
# Session tracker
# --------------------------------------------------------------------------
class UsageTracker:
    def __init__(self, log_path):
        self.records = []
        self.log_path = log_path

    def add(self, rec: CallRecord):
        self.records.append(rec)
        new_file = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(rec).keys()))
            if new_file:
                w.writeheader()
            w.writerow(asdict(rec))

    def print_call(self, rec: CallRecord):
        diff = rec.prompt_tokens - rec.est_prompt_tokens
        print(
            f"\n  tokens : prompt={rec.prompt_tokens} (est {rec.est_prompt_tokens}, "
            f"diff {diff:+d}) | cached={rec.cached_tokens} | "
            f"completion={rec.completion_tokens} | total={rec.total_tokens}"
        )
        print(
            f"  cost   : input=${rec.input_cost:.6f} + output=${rec.output_cost:.6f} "
            f"= ${rec.total_cost:.6f}"
        )
        print(f"  latency: {rec.latency_s:.2f}s")

    def print_summary(self):
        n = len(self.records)
        if n == 0:
            print("\nNo requests made.")
            return
        tot_p = sum(r.prompt_tokens for r in self.records)
        tot_c = sum(r.completion_tokens for r in self.records)
        tot_t = sum(r.total_tokens for r in self.records)
        tot_cost = sum(r.total_cost for r in self.records)
        avg_lat = sum(r.latency_s for r in self.records) / n
        top = max(self.records, key=lambda r: r.total_cost)
        in_share = (sum(r.input_cost for r in self.records) / tot_cost * 100) if tot_cost else 0

        print("\n" + "=" * 56)
        print(" SESSION SUMMARY")
        print("=" * 56)
        print(f" Requests            : {n}")
        print(f" Prompt tokens       : {tot_p:,}")
        print(f" Completion tokens   : {tot_c:,}")
        print(f" Total tokens        : {tot_t:,}")
        print(f" Total cost          : ${tot_cost:.6f}")
        print(f" Avg cost / request  : ${tot_cost / n:.6f}")
        print(f" Avg tokens / request: {tot_t / n:,.0f}")
        print(f" Input / output split: {in_share:.0f}% / {100 - in_share:.0f}% of cost")
        print(f" Avg latency         : {avg_lat:.2f}s")
        print(f" Priciest request    : ${top.total_cost:.6f} ({top.total_tokens} tokens)")
        print(f" Log file            : {self.log_path}")
        print("=" * 56)


# --------------------------------------------------------------------------
# API call
# --------------------------------------------------------------------------
def ask(client, model, messages, tracker, pricing, **kwargs):
    est = estimate_tokens(messages, model)
    start = time.perf_counter()
    resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
    latency = time.perf_counter() - start

    usage = resp.usage
    in_c, out_c, tot_c, cached, reasoning = compute_cost(usage, resp.model or model, pricing)

    rec = CallRecord(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        model=resp.model or model,
        est_prompt_tokens=est,
        prompt_tokens=usage.prompt_tokens,
        cached_tokens=cached,
        completion_tokens=usage.completion_tokens,
        reasoning_tokens=reasoning,
        total_tokens=usage.total_tokens,
        input_cost=in_c,
        output_cost=out_c,
        total_cost=tot_c,
        latency_s=latency,
    )
    tracker.add(rec)
    answer = resp.choices[0].message.content or ""
    return answer, rec


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Chat Completion API with token & cost analysis")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--prompt", action="append", help="User prompt (repeat for several)")
    p.add_argument("--file", help="Text file, one prompt per line")
    p.add_argument("--interactive", action="store_true", help="Chat loop with memory")
    p.add_argument("--system", default="You are a helpful assistant.")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    p.add_argument("--pricing", help="JSON file overriding the pricing table")
    p.add_argument("--log", default="usage_log.csv")
    args = p.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Set the OPENAI_API_KEY environment variable first.")

    pricing = dict(PRICING)
    if args.pricing:
        with open(args.pricing, encoding="utf-8") as f:
            pricing.update(json.load(f))

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    tracker = UsageTracker(args.log)

    extra = {}
    if args.max_tokens:
        extra["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        extra["temperature"] = args.temperature

    prompts = list(args.prompt or [])
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            prompts += [ln.strip() for ln in f if ln.strip()]

    try:
        if args.interactive:
            history = [{"role": "system", "content": args.system}]
            print("Interactive mode. Type 'exit' to quit.")
            while True:
                user = input("\nYou: ").strip()
                if user.lower() in {"exit", "quit", ""}:
                    break
                history.append({"role": "user", "content": user})
                answer, rec = ask(client, args.model, history, tracker, pricing, **extra)
                history.append({"role": "assistant", "content": answer})
                print(f"\nAI: {answer}")
                tracker.print_call(rec)
        elif prompts:
            for i, prompt in enumerate(prompts, 1):
                print(f"\n[{i}/{len(prompts)}] You: {prompt}")
                messages = [
                    {"role": "system", "content": args.system},
                    {"role": "user", "content": prompt},
                ]
                answer, rec = ask(client, args.model, messages, tracker, pricing, **extra)
                print(f"AI: {answer}")
                tracker.print_call(rec)
        else:
            p.error("Give --prompt, --file, or --interactive")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        tracker.print_summary()


if __name__ == "__main__":
    main()
