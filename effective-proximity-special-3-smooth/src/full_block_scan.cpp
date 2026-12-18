// Classify all odd terminal distances up to 3^M for Table 1.
// Usage: full-block-scan M (one level, 1 <= M <= 24).
// Output: m class start terminal total_gap; class 0/1/2/3 is respectively
// unit / 3-divisible / primitive nonunit g1=1 / primitive nonunit g1>1.
// A zero start marks an empty class. No logarithms or floating-point pruning.
//
// All backward states are <= 3^m, and intermediate sums <= 2*3^m.
// Ratio cross-products are <= 3^(2m) <= 3^48 < 2^77. After comparing bit
// lengths, aligning shifts leaves at most 77 bits, so uint128 is sufficient.
// The explicit level guard is part of this arithmetic guarantee.
#include <cstdint>
#include <cstdlib>
#include <iostream>

using u64 = std::uint64_t;
using u128 = __uint128_t;

struct Best {
    u64 start = 0, terminal = 1;
    unsigned shift = 0;
};

unsigned bits(u128 value) {
    u64 high = value >> 64;
    return high ? 128 - __builtin_clzll(high)
                : 64 - __builtin_clzll(static_cast<u64>(value));
}

bool larger(const Best& a, const Best& b) {
    if (!b.start) return true;
    u128 left = static_cast<u128>(a.start) * b.terminal;
    u128 right = static_cast<u128>(b.start) * a.terminal;
    unsigned lb = bits(left) + a.shift, rb = bits(right) + b.shift;
    if (lb != rb) return lb > rb;
    if (a.shift > b.shift) left <<= a.shift - b.shift;
    else right <<= b.shift - a.shift;
    return left > right;
}

int main(int argc, char** argv) {
    char* end = nullptr;
    long input = argc == 2 ? std::strtol(argv[1], &end, 10) : 0;
    if (argc != 2 || !end || *end || input < 1 || input > 24) {
        std::cerr << "usage: full-block-scan M (1 <= M <= 24)\n";
        return 1;
    }
    unsigned m = static_cast<unsigned>(input);
    u64 powers[25];
    powers[0] = 1;
    for (unsigned i = 1; i <= m; ++i) powers[i] = 3 * powers[i - 1];
    Best best[4];
    for (u64 terminal = 1; terminal <= powers[m]; terminal += 2) {
        u64 current = terminal;
        unsigned shift = 0, gap = 0;
        for (unsigned i = m; i > 0; --i) {
            u64 total = current + powers[i];
            gap = __builtin_ctzll(total);
            current = total >> gap;
            shift += gap;
        }
        Best candidate{current, terminal, shift};
        unsigned kind = current == 1 ? 0 : current % 3 == 0 ? 1 : gap == 1 ? 2 : 3;
        if (larger(candidate, best[kind])) best[kind] = candidate;
    }
    for (unsigned kind = 0; kind < 4; ++kind) {
        const auto& b = best[kind];
        std::cout << m << ' ' << kind << ' ' << b.start << ' '
                  << b.terminal << ' ' << b.shift << '\n';
    }
}
