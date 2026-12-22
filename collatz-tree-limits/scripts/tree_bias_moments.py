"""Outward-rounded constants for the stationary moment and clock energy proof."""

from flint import arb, ctx

from two_digit_entropy import linear_integral


def main():
    ctx.prec = 128
    beta = (arb(21).sqrt() - 3) / 2
    log2, log3 = arb(2).log(), arb(3).log()
    c, d = arb(3023) / 1000, arb(8) / 5
    start, anchor = 350000, 17
    eps, cap = arb(3) / 1000, arb(9) / 8
    mean_gap = 1 / (1 - beta)
    assert c * log3 > mean_gap * log2
    mean_real = (1 - beta) / (2 * beta - 1)
    clock_sd = (beta * start).sqrt() * mean_gap
    loss = (2 + (1 + start * mean_gap).log() + (1 + mean_real).log()
            + log3 + log2 * clock_sd / 2)
    row_error = ((loss + 4) / start + cap * anchor / (start - 1)
                 + (c - 1) * cap / (start * (c / (c - 1)).log()))
    surplus = -(1 - beta).log() - beta * mean_gap * beta.log() - log3
    price = (linear_integral(d) + arb(2241) / 2000 * (c-d)
             - arb(199) / 200 * (c-d-(c/d).log()) + (c-1) * eps / arb(1).exp())
    assert row_error < arb('0.002630') < arb('0.002793') < surplus - price

    # The two finite inputs are certified by tree_bias_information.cpp.
    anchor_bound = arb(7) / 20000000000
    info_sum = arb(42) / 1000 + anchor_bound * (1 + c * start * (3 + 1/eps))
    radius = arb(27) / 100
    entropy = (arb(1)/2 + radius / (6 * (1 - radius))) * info_sum
    crossing = 4 * arb(201) / 200
    stop_factor = entropy * crossing ** (arb(4)/3) / (arb(4).log() - arb(3)/4)
    assert info_sum < arb('0.1665502') and entropy < arb('0.093542')
    assert stop_factor < arb('0.940')
    print('Row and averaging error:', row_error)
    print('Lower bound for the integral margin:', surplus - price)
    print('Sum of digit information after the first digit <', info_sum)
    print('Local entropy bound:', entropy)
    print('Stopping factor at moment 7/3:', stop_factor)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O so the certificate assertions execute.')
    main()
