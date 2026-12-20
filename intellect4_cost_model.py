"""INTELLECT-4 recursive-agent cost model from listed prices.

Prices verified live on the OpenRouter models API, Dec 20, 2026:
prime-intellect/intellect-4 at $0.10/M input, $0.40/M output,
$0.01/M cached input, 1,048,576 context, 131,072 max completion,
plus a $0 free variant. No model was called. Workload shapes below
are defined assumptions, labeled as such, not measurements.
"""
import json

IN, OUT, CACHE = 0.10, 0.40, 0.01      # listed, USD per 1M tokens

def cost(input_tokens, output_tokens, cache_hit=0.0):
    eff_in = cache_hit * CACHE + (1 - cache_hit) * IN
    return (input_tokens * eff_in + output_tokens * OUT) / 1e6

def flat_run(turns=40, avg_context=200_000, out_per_turn=5_000,
             cache_hit=0.0):
    return cost(turns * avg_context, turns * out_per_turn, cache_hit)

def recursive_run(subagents=8, root_turns=40, root_context=30_000,
                  root_out=2_000, sub_turns=15, sub_context=20_000,
                  sub_out=3_000, cache_hit=0.0):
    inp = root_turns * root_context + subagents * sub_turns * sub_context
    out = root_turns * root_out + subagents * sub_turns * sub_out
    return cost(inp, out, cache_hit)

def main():
    r = {}
    # The whole window, priced.
    r["full_1m_input_usd"] = round(cost(1_048_576, 0), 4)
    r["full_1m_input_cached_usd"] = round(cost(1_048_576, 0, 1.0), 4)
    r["max_output_131k_usd"] = round(cost(0, 131_072), 4)
    # Defined long task: flat agent re-sends a 200k average context
    # for 40 turns; recursive root holds 30k after compaction and
    # fans out to scoped subagents (20k average, 15 turns each).
    for hit in (0.0, 0.5, 0.9):
        r[f"flat_40turn_cache{hit}"] = round(flat_run(cache_hit=hit), 4)
        r[f"recursive_8sub_cache{hit}"] = round(
            recursive_run(cache_hit=hit), 4)
    # Fanout scaling at 90% cache: recursion buys headroom, and the
    # bill still grows with every subagent you spawn.
    r["fanout_at_90pct_cache"] = {
        str(n): round(recursive_run(subagents=n, cache_hit=0.9), 4)
        for n in (0, 1, 4, 8, 16, 32)}
    # Break-even cache hit where flat matches recursive-8.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if flat_run(cache_hit=mid) > recursive_run(cache_hit=0.9):
            lo = mid
        else:
            hi = mid
    r["flat_cache_hit_to_match_recursive8_at_90pct"] = round(lo, 4)
    # Training scale, from Prime Intellect's launch post: RL ran
    # 1,130 steps over 9.5 days on 456 B200s, over 5M rollouts,
    # over 20,000 in flight, 60,000+ Prime Sandboxes microVMs peak.
    gpu_hours = 456 * 9.5 * 24
    r["rl_gpu_hours"] = gpu_hours
    r["rollouts_per_gpu_hour_at_5m"] = round(5_000_000 / gpu_hours, 1)
    r["gpu_seconds_per_rollout_at_5m"] = round(gpu_hours * 3600 / 5_000_000, 1)
    r["peak_sandboxes_per_inflight_rollout"] = round(60_000 / 20_000, 1)
    # Low effort ended above the starting max score using 33% fewer
    # tokens (launch post): value on a defined 1M-token episode.
    r["low_effort_saving_on_1m_token_episode_usd"] = round(
        0.33 * cost(800_000, 200_000, 0.9), 4)
    r["model_calls"] = 0
    print(json.dumps(r, indent=2))
    with open("results.json", "w") as f:
        json.dump(r, f, indent=2)

if __name__ == "__main__":
    main()
