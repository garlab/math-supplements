"""Integer interval enclosures of the stationary densities on ternary units."""

from array import array


def dyadic_power_bounds(low, high, exponent, scale):
    result_low = result_high = scale
    while exponent:
        if exponent & 1:
            result_low = result_low * low // scale
            result_high = (result_high * high + scale - 1) // scale
        exponent >>= 1
        if exponent:
            low = low * low // scale
            high = (high * high + scale - 1) // scale
    return result_low, result_high


def enclosed_depth(previous_low, previous_high, depth, bias_low, bias_high, scale):
    """Outward integer rounding of the complete cyclic resolvent.

    The first backward pass encloses its open geometric sum. Division by
    1-z**period encloses the cyclic boundary value. The second backward
    pass fills every unit using that boundary interval. All products and
    divisions use Python integers; bounds include the infinite gap tail.
    """
    modulus, coarse = 3**depth, 3 ** (depth - 1)
    period = 2 * coarse
    coefficient_low, coefficient_high = 3 * (scale - bias_high), 3 * (scale - bias_low)

    def source(x):
        if x % 9 not in (4, 7):
            return 0, 0
        parent = (2 * ((x - 1) // 3)) % coarse
        return (coefficient_low * previous_low[parent] // scale,
                (coefficient_high * previous_high[parent] + scale - 1) // scale)

    low = high = 0
    x = (modulus + 1) // 2
    for _ in range(period):
        source_low, source_high = source(x)
        low = source_low + bias_low * low // scale
        high = source_high + (bias_high * high + scale - 1) // scale
        x = (x + modulus * (x & 1)) // 2
    assert x == (modulus + 1) // 2
    power_low, power_high = dyadic_power_bounds(bias_low, bias_high, period, scale)
    assert 0 <= power_low <= power_high < scale
    low = low * scale // (scale - power_low)
    high = (high * scale + scale - power_high - 1) // (scale - power_high)

    current_low = array('Q', [0]) * modulus
    current_high = array('Q', [0]) * modulus
    sum_low = sum_high = 0
    for _ in range(period):
        source_low, source_high = source(x)
        low = source_low + bias_low * low // scale
        high = source_high + (bias_high * high + scale - 1) // scale
        assert 0 < low <= high < 2**64
        current_low[x], current_high[x] = low, high
        sum_low += low
        sum_high += high
        x = (x + modulus * (x & 1)) // 2
    assert sum_low <= period * scale <= sum_high
    return current_low, current_high
