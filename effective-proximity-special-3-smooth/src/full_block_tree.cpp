// Exact branch-and-bound for the largest block product at a fixed level.
// Usage: full-block-tree M [UNIT_SEED_TERMINAL] < certified-bounds.txt
// Generate the input with tree_bounds.py; arbitrary input tables
// are not certificates. All pruning and winner comparisons use integers.
//
// It first proves the unit-start maximum, then searches primitive nonunit
// starts. COUNTEREXAMPLE stops on a strict improvement; EQUALITY means the
// entire remaining capped search has been excluded.
//
// At M<=35, states <=3^M<2^56, sums <=2*3^M<2^57, and ratio cross-products
// <=3^(2M)<2^111. Equal-bit-length shift alignment stays within 111 bits.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>

using u64 = std::uint64_t;
using u128 = __uint128_t;

struct Best { u64 start = 0, terminal = 1; int total = 0; };
struct TwoStep { u64 terminal; int total; };

static int level, scale, block_size, logs[1025], block[36][6], suffix[36];
static int best_lower;
static u64 powers[36], caps[36], root, nodes = 0, prunes = 0;
static Best best;

unsigned bits(u128 value) {
    u64 high = value >> 64;
    return high ? 128 - __builtin_clzll(high)
                : 64 - __builtin_clzll(static_cast<u64>(value));
}

// Exact continuation for levels i+1 and i+2, with power=3^(i+1).
// Let a=power, h the first feasible gap, and Y=2^h*distance. For each
// first gap, take the smallest feasible last gap. From h+2 on, that gap
// is one and the gain decreases. If h+1 needs two last bits, it beats
// (h+2,1) at the same total with a smaller terminal; otherwise (h+1,1)
// already beats (h+2,1). For Y<=5a/4 the gain from h+1 is Y/(Y-7a/8),
// below the gain Y/(Y-a-3a/2^k) from (h,k). For Y>5a/4 it is
// Y/(Y-5a/4), which wins exactly for k>=4, equivalently Y<11a/8.
TwoStep best_two_step_tail(u64 power, u64 distance) {
    u64 quotient = power / distance;
    int first = quotient ? std::max(1, static_cast<int>(bits(quotient))) : 1;
    u128 scaled = static_cast<u128>(distance) << first;
    if (static_cast<u128>(5) * power < 4 * scaled
        && 8 * scaled < static_cast<u128>(11) * power) {
        ++first;
        scaled *= 2;
    }
    u64 middle = static_cast<u64>(scaled - power);
    quotient = 3 * power / middle;
    int last = quotient ? std::max(1, static_cast<int>(bits(quotient))) : 1;
    u64 terminal = static_cast<u64>((static_cast<u128>(middle) << last) - 3 * power);
    return TwoStep{terminal, first + last};
}

bool larger(const Best& a, const Best& b) {
    if (!b.start) return true;
    u128 left = static_cast<u128>(a.start) * b.terminal;
    u128 right = static_cast<u128>(b.start) * a.terminal;
    int lb = bits(left) + a.total, rb = bits(right) + b.total;
    if (lb != rb) return lb > rb;
    if (a.total > b.total) left <<= a.total - b.total;
    else right <<= b.total - a.total;
    return left > right;
}

// Bounds for scale*log2(n), obtained from exact powers in the input table.
int lower_log(u64 n) {
    int shift = std::max(0, static_cast<int>(bits(n)) - 10);
    return logs[n >> shift] + shift * scale;
}

int upper_log(u64 n) {
    int shift = std::max(0, static_cast<int>(bits(n)) - 10);
    return logs[(n >> shift) + (shift ? 1 : 0)] + 1 + shift * scale;
}

void offer(u64 terminal, int total) {
    Best candidate{root, terminal, total};
    if (larger(candidate, best)) {
        best = candidate;
        best_lower = total * scale + lower_log(root) - upper_log(terminal);
    }
}

int future_bound(int i, u64 distance) {
    int answer = suffix[i], sum = 0;
    for (int j = i + 1; j <= level; ++j) {
        if (2 * distance <= powers[j]) break;
        distance = 2 * distance - powers[j];
        sum += upper_log(distance + powers[j]) - lower_log(distance);
        answer = std::min(answer, sum + suffix[j]);
    }
    return answer;
}

void search(int i, u64 distance, int total) {
    ++nodes;
    if (i == level) { offer(distance, total); return; }
    if (level - i == 2) {
        TwoStep tail = best_two_step_tail(powers[i + 1], distance);
        offer(tail.terminal, total + tail.total);
        return;
    }

    // If the all-one tail is positive, it minimizes every tail distance,
    // hence maximizes the conditional product exactly.
    u64 minimal = distance;
    bool positive = true;
    for (int j = i + 1; j <= level; ++j) {
        if (2 * minimal <= powers[j]) { positive = false; break; }
        minimal = 2 * minimal - powers[j];
    }
    if (positive) { offer(minimal, total + level - i); return; }

    u64 quotient = powers[i + 1] / distance;
    int gap = quotient ? std::max(1, static_cast<int>(bits(quotient))) : 1;
    for (;; ++gap) {
        u128 scaled = static_cast<u128>(distance) << gap;
        if (scaled > static_cast<u128>(caps[i + 1]) + powers[i + 1]) break;
        u64 next = static_cast<u64>(scaled) - powers[i + 1];
        int upper = (total + gap) * scale + upper_log(root) - lower_log(next)
                    + future_bound(i + 1, next);
        // This also excludes larger gaps: the exact prefix product decreases,
        // and each lower-distance tail bound used here remains valid and
        // decreases. Monotonicity of rounded log differences is not assumed.
        if (upper <= best_lower) { ++prunes; break; }
        search(i + 1, next, total + gap);
    }
}

Best backward(u64 terminal) {
    u64 current = terminal;
    int total_gap = 0;
    for (int i = level; i > 0; --i) {
        u64 sum = current + powers[i];
        int gap = __builtin_ctzll(sum);
        current = sum >> gap;
        total_gap += gap;
    }
    return Best{current, terminal, total_gap};
}

void report(const char* tag) {
    std::cout << tag << ' ' << level << ' ' << best.start << ' '
              << best.terminal << ' ' << best.total << " nodes=" << nodes
              << " prunes=" << prunes << std::endl;
}

int main(int argc, char** argv) {
    char* end = nullptr;
    long requested = argc >= 2 ? std::strtol(argv[1], &end, 10) : 0;
    if (argc < 2 || argc > 3 || !end || *end || requested < 1 || requested > 35) {
        std::cerr << "usage: full-block-tree M [UNIT_SEED_TERMINAL], 1 <= M <= 35\n";
        return 1;
    }
    level = static_cast<int>(requested);
    int max_level;
    std::cin >> max_level >> scale >> block_size;
    if (!std::cin || max_level < level || max_level > 35 || scale != 1024
        || block_size < 1 || block_size > 5) return 2;
    for (int n = 1; n <= 1024; ++n) std::cin >> logs[n];
    for (int m = 1; m <= max_level; ++m)
        for (int t = 1; t <= block_size; ++t) std::cin >> block[m][t];
    if (!std::cin) return 3;

    powers[0] = 1;
    for (int i = 1; i <= level; ++i) powers[i] = 3 * powers[i - 1];
    caps[level] = powers[level];
    for (int i = level; i > 0; --i) caps[i - 1] = (caps[i] + powers[i]) / 2;
    suffix[level] = 0;
    for (int i = level - 1; i >= 0; --i) {
        suffix[i] = 1000000000;
        for (int t = 1; t <= std::min(block_size, level - i); ++t)
            suffix[i] = std::min(suffix[i], block[i + t][t] + suffix[i + t]);
    }

    root = 1;
    if (argc == 3) {
        u64 seed = std::strtoull(argv[2], &end, 10);
        if (*end || !seed || seed % 2 == 0 || seed > powers[level]) return 4;
        best = backward(seed);
        if (best.start != 1) return 5;
    } else {
        u64 distance = 1;
        int total = 0;
        for (int i = 1; i <= level; ++i) {
            int gap = 1;
            while ((static_cast<u128>(distance) << gap) <= powers[i]) ++gap;
            distance = (distance << gap) - powers[i];
            total += gap;
        }
        best = Best{1, distance, total};
    }
    best_lower = best.total * scale + lower_log(best.start) - upper_log(best.terminal);
    search(0, 1, 0);
    report("UNIT");
    Best unit = best;

    for (root = 5; root <= caps[0]; root += 2) {
        if (root % 3 == 0) continue;  // Divisible starts are bounded in the README.
        if (future_bound(0, root) <= best_lower) break;
        search(0, root, 0);
        if (larger(best, unit)) { report("COUNTEREXAMPLE"); return 0; }
    }
    report("EQUALITY");
    return 0;
}
