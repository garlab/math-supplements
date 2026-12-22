// Integer enclosures of conditional digit information at fixed geometric biases.
// Densities are relative to unit Haar. All stored endpoints are in units of 2^-48.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

#ifdef NDEBUG
#error The certificate requires assertions.
#endif

using U64 = std::uint64_t;
using U128 = __uint128_t;
constexpr U64 scale = U64{1} << 48;

struct Bounds {
    U64 lo;
    U64 hi;
};

U64 ceil_div(U128 n, U64 d) {
    const U128 quotient = (n + d - 1) / d;
    assert(quotient <= std::numeric_limits<U64>::max());
    return static_cast<U64>(quotient);
}

// Compact array index of a unit in its least nonnegative representative.
unsigned index_of(unsigned x) {
    assert(x % 3 != 0);
    return x - 1 - x / 3;
}

int main(int argc, char** argv) {
    const auto mode = argc == 2 ? std::string_view(argv[1]) : std::string_view();
    const bool endpoint = mode == "--surplus-endpoint";
    const bool deep = mode == "--depth-19";
    const unsigned numerator = mode == "--left" ? 791287 : mode == "--right" ? 791289 : 0;
    if (argc != 1 && !endpoint && !numerator && !deep) {
        std::cerr << "Usage: " << argv[0] << " [--surplus-endpoint|--left|--right|--depth-19]\n";
        return 2;
    }
    const U64 bias = numerator ? U64(U128(numerator) * scale / 1000000)
                               : endpoint ? 215130688455179 : 222727728440272;
    if (numerator) {
        assert(U128(bias) * 1000000 <= U128(numerator) * scale);
        assert(U128(numerator) * scale < U128(bias + 1) * 1000000);
    } else if (endpoint) {
        // floor(scale * (1-1/sqrt(18)))
        const U128 gap = scale - bias;
        const U128 square = U128(scale) * scale;
        assert(18 * (gap - 1) * (gap - 1) < square && square < 18 * gap * gap);
    } else {
        // floor(scale * (sqrt(21)-3)/2)
        const U128 radicand = U128(21) * scale * scale;
        const U128 root = 2 * bias + 3 * scale;
        assert(root * root < radicand && radicand < (root + 2) * (root + 2));
    }
    const U128 twice_square = U128(2) * scale * scale;
    std::vector<Bounds> previous = {
        {U64(twice_square / (scale + bias + 1)), ceil_div(twice_square, scale + bias)},
        {U64(U128(2) * scale * bias / (scale + bias)),
         ceil_div(U128(2) * scale * (bias + 1), scale + bias + 1)}
    };
    U64 max_previous = std::max(previous[0].hi, previous[1].hi);
    const unsigned last = deep ? 19 : 17;
    unsigned coarse = 3;
    U64 early = 0;
    for (unsigned h = 2; h <= last; ++h, coarse *= 3) {
        const unsigned modulus = 3 * coarse, period = 2 * coarse;
        std::vector<Bounds> current(h < last ? (deep ? coarse : period) : 0);
        // At a class-two unit u the first step must be a doubling.
        // In deep mode store only the class-one entries.
        const auto prior = [&](unsigned u) -> Bounds {
            if (!deep) return previous[index_of(u)];
            assert(u < coarse && u % 3);
            if (u % 3 == 1) return previous[u / 3];
            const auto v = previous[((2 * u) % coarse) / 3];
            return {U64(U128(bias) * v.lo / scale), ceil_div(U128(bias + 1) * v.hi, scale)};
        };
        // Eligible runs have one parity, with total weight at most 3/(1+bias/scale).
        assert(2 * bias > scale);
        assert(max_previous < 2 * scale);
        Bounds carry{0, 2 * max_previous};
        unsigned x = 1;
        // Start 200 doublings ahead of 1, then walk back to 1 and around the cycle.
        constexpr unsigned warm = 200;
        for (unsigned j = 0; j < warm; ++j) x = (2 * x) % modulus;
        U128 information_sum = 0;
        U64 max_current = 0, max_ppb = 0;
        for (unsigned j = 0; j < warm + period; ++j) {
            x = (x + (x % 2) * modulus) / 2;
            U128 lo = U128(bias) * carry.lo, hi = U128(bias + 1) * carry.hi;
            if (x % 9 == 4 || x % 9 == 7) {
                const auto child = prior((2 * (x / 3)) % coarse);
                lo += U128(3 * (scale - bias - 1)) * child.lo;
                hi += U128(3 * (scale - bias)) * child.hi;
            }
            carry = {U64(lo / scale), ceil_div(hi, scale)};
            if (j + 1 == warm) assert(x == 1);
            if (j < warm) continue;
            assert((x == 1) == (j + 1 == warm + period));
            assert(carry.lo > scale / 2 && carry.lo <= carry.hi && carry.hi < 2 * scale);
            if (h < last && (!deep || x % 3 == 1)) current[deep ? x / 3 : index_of(x)] = carry;
            max_current = std::max(max_current, carry.hi);
            const auto parent = prior(x % coarse);
            assert(parent.lo > 0);
            const U64 diff = std::max(carry.hi, parent.hi) - std::min(carry.lo, parent.lo);
            information_sum += ceil_div(U128(diff) * diff, parent.lo);
            if (deep) max_ppb = std::max(max_ppb, ceil_div(U128(diff) * 1000000000, parent.lo));
            if (h == 2) {
                const U64 radius = endpoint ? 40 : 27;
                assert(100 * carry.lo >= (100 - radius) * parent.hi);
                assert(100 * carry.hi <= (100 + radius) * parent.lo);
            }
        }
        const U64 information = ceil_div(information_sum, period);
        std::cout << "J_" << h << " <= " << information << "/2^48\n";
        if (deep) std::cout << "Max relative change <= " << max_ppb << "/10^9\n" << std::flush;
        if (h < last) early += information;
        else if (endpoint) assert(U128(information) * 200000000 < scale);
        else assert(U128(information) * 20000000000ULL < 7 * scale);
        previous.swap(current);
        max_previous = max_current;
    }
    assert(U128(early) * 1000 < (endpoint ? 58 : 42) * scale);
}
