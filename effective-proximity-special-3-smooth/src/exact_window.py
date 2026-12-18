"""Exact finite search using Proposition 2.2 of the manuscript.

Every maximizer has odd delta <= 3**k. Scan this finite range, reconstruct the
unique candidate, and compare ratios and window thresholds with integer arithmetic.
Runtime O(k * 3**k), ignoring integer bit costs. No floating-point pruning.
"""
import argparse
import math

from chain import backward_data


def ceil_log2_ratio(numerator, denominator):
    """Least integer h with 2**h >= numerator / denominator, for positive integers."""
    h = numerator.bit_length() - denominator.bit_length()
    if h >= 0:
        return h + ((denominator << h) < numerator)
    return h + (denominator < (numerator << -h))


def exact_rstar(k):
    if k < 1:
        raise ValueError("k must be positive")
    best_beta, best_delta, best_chain = 0, 1, None
    for delta in range(1, 3**k + 1, 2):
        candidate = backward_data(delta, k)
        if candidate is None:
            continue
        o, gaps, beta = candidate
        if (best_delta << beta) > (delta << best_beta):
            best_beta, best_delta, best_chain = beta, delta, (o, gaps)
    wk = (3**(k + 1) + 1) // 2
    threshold = best_beta + ceil_log2_ratio(wk, best_delta)
    return best_beta, best_delta, threshold, best_chain


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kmax", type=int, nargs="?", default=10)
    args = parser.parse_args()
    for k in range(1, args.kmax + 1):
        beta, delta, threshold, _ = exact_rstar(k)
        print(f"k={k} beta={beta} delta={delta} L_k={threshold} "
              f"log2R*={beta - math.log2(delta):.6f}", flush=True)
