from intellect4_cost_model import cost, flat_run, recursive_run
assert abs(cost(1_000_000, 0) - 0.10) < 1e-9
assert abs(cost(0, 1_000_000) - 0.40) < 1e-9
assert recursive_run(cache_hit=0.0) < flat_run(cache_hit=0.0)
assert recursive_run(cache_hit=0.9) > flat_run(cache_hit=0.9)
print("ok: listed rates, recursion wins cold cache, loses at 90% cache")
