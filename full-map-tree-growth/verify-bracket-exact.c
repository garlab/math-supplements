/* Exact integer certificates for the deep depth-k bracket on gamma.
 * Companion to verify-bracket-deep.c; the analogue of certified-bracket.tex's k=12
 * integer certification, at greater depth.
 *
 *   cc -O3 -march=native -o /tmp/bx verify-bracket-exact.c -lm
 *   /tmp/bx 17 lower 12637264 10000000      # certify rho_17^- >= 12637264/10^7
 *   /tmp/bx 17 upper 12637990 10000000      # certify rho_17^+ <= 12637990/10^7
 *
 * With lambda = p/q and a positive INTEGER vector u, the Collatz-Wielandt tests are pure
 * integer inequalities (no float enters the verification):
 *
 *   lower:  p q u[2r] + q^2 OPTmin_t u[...]  >=  p^2 u[r]   for every live r
 *   upper:  p q u[2r] + q^2 OPTmax_t u[...]  <=  p^2 u[r]   for every state r
 *
 * u's provenance -- a rounded float eigenvector -- is irrelevant; the displayed
 * inequality is what carries the proof.  Products are taken in __int128.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static long long M, Mm;

static long long p3(int k){ long long r = 1; while (k--) r *= 3; return r; }

static long double ld128(__int128 x)
{
    int neg = x < 0; if (neg) x = -x;
    unsigned long long hi = (unsigned long long)(x >> 64), lo = (unsigned long long)x;
    long double r = (long double)hi * 18446744073709551616.0L + (long double)lo;
    return neg ? -r : r;
}

int main(int argc, char **argv)
{
    if (argc < 5) { fputs("usage: bx k lower|upper p q\n", stderr); return 2; }
    int k = atoi(argv[1]);
    int lower = (argv[2][0] == 'l');
    long long P = atoll(argv[3]), Q = atoll(argv[4]);
    M = p3(k); Mm = p3(k - 1);
    double lam = (double)P / (double)Q;

    double *u = malloc(M * sizeof(double)), *nu = malloc(M * sizeof(double));
    long long *w = malloc(M * sizeof(long long));
    if (!u || !nu || !w) { fputs("oom\n", stderr); return 1; }

    /* --- float phase: propose a vector (provenance irrelevant to the proof) --- */
    for (long long r = 0; r < M; r++) u[r] = 1.0;
    double l2 = lam * lam;
    for (int it = 0; it < 1400; it++) {
        double mx = 0.0;
        for (long long r = 0; r < M; r++) {
            if (r % 3 == 0) { nu[r] = 0.0; continue; }
            long long d = 2 * r; if (d >= M) d -= M;
            double val = lam * u[d];
            if (r % 3 == 1) {
                long long s0 = (r - 1) / 3;
                if (s0 % 3) {
                    long long b = 2 * s0; if (b >= M) b -= M;
                    long long f = b % Mm;
                    double a0 = u[f], a1 = u[f + Mm], a2 = u[f + 2 * Mm];
                    double o = lower ? (a0 < a1 ? a0 : a1) : (a0 > a1 ? a0 : a1);
                    o = lower ? (o < a2 ? o : a2) : (o > a2 ? o : a2);
                    val += o;
                }
            }
            nu[r] = val / l2;
            if (nu[r] > mx) mx = nu[r];
        }
        for (long long r = 0; r < M; r++) u[r] = nu[r] / mx;
    }
    free(nu);

    /* --- round to integers.  The scale must beat the margin: relative rounding error
     * is 1/SC at the smallest entry, and the margin is |rho_k - lambda|/lambda, which is
     * ~1e-7 at these depths.  SC is chosen so the largest entry still fits int64. --- */
    double mn = 1e300, mxu = 0.0;
    for (long long r = 0; r < M; r++) {
        if (r % 3 && u[r] > 0 && u[r] < mn) mn = u[r];
        if (u[r] > mxu) mxu = u[r];
    }
    double SC = 4.0e18 / (mxu / mn);               /* so max entry ~ 4e18 < 2^63 */
    if (SC > 1e15) SC = 1e15;
    for (long long r = 0; r < M; r++) {
        double v = u[r] / mn * SC;
        long long q = (long long)llround(v);
        w[r] = (r % 3 == 0) ? (lower ? 0 : (q < 1 ? 1 : q)) : (q < 1 ? 1 : q);
    }
    fprintf(stderr, "   [dynamic range max/min = %.3e, scale = %.3e, "
            "relative rounding ~ %.1e]\n", mxu / mn, SC, 1.0 / SC);
    free(u);

    /* --- a checksum of the integer weight vector, so the certificate is auditable
     * without shipping 3 GB: FNV-1a over the little-endian 64-bit weights. --- */
    unsigned long long h = 1469598103934665603ULL;
    for (long long r = 0; r < M; r++) {
        unsigned long long v = (unsigned long long)w[r];
        for (int b = 0; b < 8; b++) {
            h ^= (v >> (8 * b)) & 0xFF;
            h *= 1099511628211ULL;
        }
    }

    /* --- exact integer verification --- */
    long long bad = 0, tested = 0;  double worst_rel = 1e300;
    for (long long r = 0; r < M; r++) {
        if (lower && r % 3 == 0) continue;
        long long d = 2 * r; if (d >= M) d -= M;
        __int128 lhs = (__int128)P * Q * w[d];
        if (r % 3 == 1) {
            long long s0 = (r - 1) / 3;
            if (s0 % 3 || !lower) {
                long long b = 2 * s0; if (b >= M) b -= M;
                long long f = b % Mm;
                long long a0 = w[f], a1 = w[f + Mm], a2 = w[f + 2 * Mm];
                long long o = lower ? (a0 < a1 ? a0 : a1) : (a0 > a1 ? a0 : a1);
                o = lower ? (o < a2 ? o : a2) : (o > a2 ? o : a2);
                if (lower && s0 % 3 == 0) o = 0;
                lhs += (__int128)Q * Q * o;
            }
        }
        __int128 rhs = (__int128)P * P * w[r];
        __int128 slack = lower ? lhs - rhs : rhs - lhs;
        if (slack < 0) bad++;
        double rel = (double)(ld128(slack) / ld128(rhs));
        if (rel < worst_rel) worst_rel = rel;
        tested++;
    }
    printf("k=%d  %s  lambda = %lld/%lld = %.9f\n", k, lower ? "lower" : "upper", P, Q, lam);
    printf("   states tested %lld, violations %lld, worst relative slack %.3e\n",
           tested, bad, worst_rel);
    printf("   weight vector: %lld positive integers, scale %.0e, FNV-1a checksum %016llx\n",
           M, SC, h);
    printf("   ==> %s: rho_%d^%c %s %lld/%lld  (%.9f)\n",
           bad ? "FAILED" : "CERTIFIED", k, lower ? '-' : '+',
           lower ? ">=" : "<=", P, Q, lam);
    free(w);
    return bad ? 1 : 0;
}
