"""Derive L_k through 26 from retained integer-search records.

Recompute global maxima independently through 12. At larger levels validate
the recorded witnesses and exact ceiling conversion, not the historical
exhaustion of billions of tree nodes. See the release README to rerun those.
"""
import argparse
import csv
from decimal import Decimal, localcontext
from itertools import accumulate
from pathlib import Path

from chain import backward_data
from exact_window import exact_rstar, ceil_log2_ratio


def check_publication(rows, data, manuscript):
    bfile = (data / 'window-cutoffs-bfile.txt').read_text()
    assert bfile == ''.join(f"{row['k']} {row['L']}\n" for row in rows)
    if manuscript is None:
        return
    table = manuscript.read_text().split(r'\label{tab:cutoffs}', 1)[0]
    body = table.rsplit(r'\midrule', 1)[1].split(r'\bottomrule', 1)[0]
    pairs = [line.strip().removesuffix(r'\\').split('&') for line in body.splitlines() if line.strip()]
    assert len(pairs) * 2 == len(rows) and all(len(row) == 10 for row in pairs)
    cells = [row[:5] for row in pairs] + [row[5:] for row in pairs]
    with localcontext() as context:
        context.prec = 50
        for row, printed in zip(rows, cells):
            logarithm = Decimal(row['beta']) - Decimal(row['delta']).ln() / Decimal(2).ln()
            assert [cell.strip() for cell in printed] == [
                row['k'], row['beta'], row['delta'], f'{logarithm:.3f}', row['L']]
    print('PASS: every printed Table 1 cell agrees with the CSV and the OEIS term file.')


def main(manuscript=None):
    data = Path(__file__).resolve().parents[1] / 'data'
    rows = list(csv.DictReader((data/'window-cutoffs-2026-10-19.csv').open()))
    assert [int(r['k']) for r in rows] == list(range(1, 27))
    expected = [6,9,15,18,22,27,32,36,39,48,50,54,58,64,69,74,80,85,89,96,102,107,118,121,125,132]
    check_publication(rows, data, manuscript)
    previous_product = (1, 1)
    for row, want in zip(rows, expected):
        k, beta, delta, cutoff = (int(row[key]) for key in ('k','beta','delta','L'))
        witness = backward_data(delta, k)
        assert witness is not None and witness[0] == 1 and witness[2] == beta
        width = (3**(k+1)+1)//2
        shift = ceil_log2_ratio(width, delta)
        assert delta < width
        assert delta*2**(shift-1) < width <= delta*2**shift
        assert cutoff == beta+shift == want
        # Reconstruct the special representation by its defining sum, then
        # exhibit a point in the last occupied window. Test the strict/open
        # boundary separately from the ceiling helper and saved cutoff list.
        exponents = (0, *accumulate(witness[1]))
        value = sum(3**j*2**(exponents[-1]-e) for j, e in enumerate(exponents))
        assert value == 2**beta-delta and 2**(beta-1) < value < 2**beta
        last = value*2**(shift-1)
        assert 2**(cutoff-1)-width < last <= 2**(cutoff-1)
        assert 2*last <= 2**cutoff-width
        records = [list(map(int,line.split())) for line in (data/row['source']).read_text().splitlines()
                   if line.strip() and not line.startswith('#')]
        if k <= 21:
            classes = [r for r in records if r[0] == k]
            assert sorted(r[1] for r in classes) == [0, 1, 2, 3]
            assert [k,0,1,delta,beta-1] in classes
            assert all((start * delta << total) <= (terminal << (beta-1))
                       for _, _, start, terminal, total in classes)
        else:
            matches = [r for r in records if r[1] == k]
            assert matches and all(r[3:6] == [1,delta,beta-1] for r in matches)
            # A start divisible by three contributes at most twice the previous
            # capped block maximum (divide the distances after step one by three).
            numerator, denominator = previous_product
            assert denominator << (beta-1) > 2 * numerator * delta
        previous_product = (1 << (beta-1), delta)
        if k <= 12:
            assert exact_rstar(k)[:3] == (beta,delta,cutoff)
    # An actual level-two chain hits the excluded left endpoint on scaling:
    # 121=9+3*16+64 lies in (114,128], but 242=256-w_2 is excluded.
    assert backward_data(7, 2) == (1, (2, 4), 7)
    assert ceil_log2_ratio(14, 7) == 1
    assert 128-14 < 121 < 128 and 2*121 == 256-14
    print('PASS: all 26 witnesses, exact integer ceilings, and retained source-record comparisons.')
    print('PASS: all 26 defining sums, last occupied windows, and first excluded multiples (including the open-left convention).')
    print('PASS: independent terminal-distance exhaustion through k=12.')
    print('L_1..L_26 =', expected)
    print('The large k=13..26 exhaustive searches were not repeated; their records and reproduction code are retained.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O/-OO: verification uses assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript', type=Path, help='also compare the printed five-column table')
    main(parser.parse_args().manuscript)
