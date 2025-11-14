import itertools
import time
import random


def generate_instance(n1, n2, coef_range=(-10, 10), seed=None):
    """
    Generate a random binary polynomial instance with no cross-set terms.
    - n1: number of variables in set 1
    - n2: number of variables in set 2
    Returns: obj1, lin1, obj2, lin2 dicts
    """
    if seed is not None:
        random.seed(seed)
    # Quadratic coefficients for set1
    obj1 = {(i, j): random.randint(*coef_range) for i in range(n1) for j in range(i + 1, n1)}
    # Linear coefficients for set1
    lin1 = {i: random.randint(*coef_range) for i in range(n1)}
    # Quadratic coefficients for set2
    obj2 = {(i, j): random.randint(*coef_range) for i in range(n2) for j in range(i + 1, n2)}
    # Linear coefficients for set2
    lin2 = {i: random.randint(*coef_range) for i in range(n2)}
    return obj1, lin1, obj2, lin2


def objective_value(bits, n1, obj1, lin1, obj2, lin2):
    """Compute polynomial value for a full assignment bits[0..n1+n2-1]."""
    val = 0
    # set1
    for (i, j), coef in obj1.items():
        val += coef * bits[i] * bits[j]
    for i, coef in lin1.items():
        val += coef * bits[i]
    # set2 (offset indices by n1)
    for (i, j), coef in obj2.items():
        val += coef * bits[n1 + i] * bits[n1 + j]
    for i, coef in lin2.items():
        val += coef * bits[n1 + i]
    return val


def constraints_ok(sum1, sum2, cfg):
    """
    Check all constraints in cfg using only sum1 and sum2.

    cfg keys:
      k_total, k1_min, k1_max, k2_min, k2_max,
      r_max, diff_max, prod_max, weighted_max,
      parity_even (bool)
    """
    k_total = cfg["k_total"]
    k1_min = cfg["k1_min"]
    k1_max = cfg["k1_max"]
    k2_min = cfg["k2_min"]
    k2_max = cfg["k2_max"]
    r_max = cfg["r_max"]
    diff_max = cfg["diff_max"]
    prod_max = cfg["prod_max"]
    weighted_max = cfg["weighted_max"]
    parity_even = cfg["parity_even"]

    # 1) Global cardinality
    if sum1 + sum2 > k_total:
        return False

    # 2) Block upper bounds
    if sum1 > k1_max or sum2 > k2_max:
        return False

    # 3) Block lower bounds
    if sum1 < k1_min or sum2 < k2_min:
        return False

    # 4) Nonlinear circle constraint
    if sum1 * sum1 + sum2 * sum2 > r_max:
        return False

    # 5) Balance / difference constraint
    if abs(sum1 - sum2) > diff_max:
        return False

    # 6) Product constraint
    if sum1 * sum2 > prod_max:
        return False

    # 7) Weighted cardinality
    if 2 * sum1 + 3 * sum2 > weighted_max:
        return False

    # 8) Parity constraint (even total)
    if parity_even and ((sum1 + sum2) % 2 != 0):
        return False

    return True


def one_node_dp(n1, n2, cfg, obj1, lin1, obj2, lin2):
    """Brute-force enumeration with all constraints."""
    best = float('inf')
    for bits in itertools.product([0, 1], repeat=n1 + n2):
        sum1 = sum(bits[:n1])
        sum2 = sum(bits[n1:])
        if not constraints_ok(sum1, sum2, cfg):
            continue
        val = objective_value(bits, n1, obj1, lin1, obj2, lin2)
        best = min(best, val)
    return best


def modified_dp(n1, n2, cfg, obj1, lin1, obj2, lin2):
    """
    Two-bag DP:
    - Build table1 over first n1 vars (local cardinality filter).
    - Build table2 over next n2 vars.
    - Merge enforcing all global + nonlinear constraints in terms of (sum1, sum2).
    """
    k_total = cfg["k_total"]
    k1_min = cfg["k1_min"]
    k1_max = cfg["k1_max"]
    k2_min = cfg["k2_min"]
    k2_max = cfg["k2_max"]

    table1 = []  # (sum1, val1)
    for bits1 in itertools.product([0, 1], repeat=n1):
        sum1 = sum(bits1)
        # local filters: block bounds + trivial global upper bound
        if sum1 < k1_min or sum1 > min(k1_max, k_total):
            continue
        val1 = 0
        for (i, j), coef in obj1.items():
            val1 += coef * bits1[i] * bits1[j]
        for i, coef in lin1.items():
            val1 += coef * bits1[i]
        table1.append((sum1, val1))

    table2 = []  # (sum2, val2)
    for bits2 in itertools.product([0, 1], repeat=n2):
        sum2 = sum(bits2)
        if sum2 < k2_min or sum2 > min(k2_max, k_total):
            continue
        val2 = 0
        for (i, j), coef in obj2.items():
            val2 += coef * bits2[i] * bits2[j]
        for i, coef in lin2.items():
            val2 += coef * bits2[i]
        table2.append((sum2, val2))

    best = float('inf')
    for sum1, val1 in table1:
        for sum2, val2 in table2:
            if constraints_ok(sum1, sum2, cfg):
                best = min(best, val1 + val2)
    return best


def build_constraint_config(n1, n2):
    """
    Build a 'reasonable' constraint set so the problem is likely feasible.
    You can tweak these formulas as you like.
    """
    # total possible ones
    n_total = n1 + n2

    # Global cardinality upper bound: about 70% of all vars
    k_total = int(0.7 * n_total)

    # Block bounds: between 1 and about 60% of block size
    k1_max = max(1, int(0.6 * n1))
    k2_max = max(1, int(0.6 * n2))
    k1_min = 1
    k2_min = 1

    # Circle constraint: choose radius between (k_total^2 / 2) and k_total^2
    r_max = int(0.75 * (k_total ** 2))

    # Max difference allowed between block sums
    diff_max = max(1, k_total // 3)

    # Product constraint
    prod_max = int((k_total ** 2) / 4)

    # Weighted cardinality constraint
    weighted_max = int(2.5 * k_total)

    # Parity: enforce even total
    parity_even = True

    return {
        "k_total": k_total,
        "k1_min": k1_min,
        "k1_max": k1_max,
        "k2_min": k2_min,
        "k2_max": k2_max,
        "r_max": r_max,
        "diff_max": diff_max,
        "prod_max": prod_max,
        "weighted_max": weighted_max,
        "parity_even": parity_even,
    }


def measure_instance(n1, n2, reps=500, seed=0):
    """
    Generate an instance, solve with both methods, and print timings.
    """
    obj1, lin1, obj2, lin2 = generate_instance(n1, n2, seed=seed)
    cfg = build_constraint_config(n1, n2)

    # warm-up
    opt_bf = one_node_dp(n1, n2, cfg, obj1, lin1, obj2, lin2)
    opt_dp = modified_dp(n1, n2, cfg, obj1, lin1, obj2, lin2)
    assert opt_bf == opt_dp, f"Mismatch! brute={opt_bf}, dp={opt_dp}"

    t0 = time.perf_counter()
    for _ in range(reps):
        one_node_dp(n1, n2, cfg, obj1, lin1, obj2, lin2)
    t1 = time.perf_counter()

    for _ in range(reps):
        modified_dp(n1, n2, cfg, obj1, lin1, obj2, lin2)
    t2 = time.perf_counter()

    bf_time = (t1 - t0) / reps
    dp_time = (t2 - t1) / reps

    print(
        f"n1={n1}, n2={n2}, cfg={cfg}: "
        f"Brute-force = {bf_time*1e6:.1f} μs, Two-bag DP = {dp_time*1e6:.1f} μs, "
        f"optimum bf= {opt_bf}"
        f"optimum dp= {opt_dp}"
    )


if __name__ == "__main__":
    # Example runs with extra constraints
    instances = [
        (9, 9),
        (8, 8),
        (10, 10)
    ]
    for n1, n2 in instances:
        measure_instance(n1, n2, reps=1, seed=42)
