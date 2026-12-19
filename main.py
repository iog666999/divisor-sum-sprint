"""Divisor-sum sprint solver.

For each input integer X (2 <= X <= 2**62 - 1) print sigma(X), the sum of
all positive divisors of X.

Method, chosen so the expensive step is only ever spent on numbers that
really need it:

* One gcd against the primorial of the primes below 1000 tells whether X
  has any small prime factor at all, and if so which ones; those are
  divided out with their exponents.  Primes and hard semiprimes skip
  trial division entirely.
* A deterministic Miller-Rabin test (the seven bases that decide every
  integer below 2**64) settles primality; the modular exponentiations
  run in C through the built-in pow().
* Perfect squares are recognised with isqrt() instead of Pollard rho,
  which would need about sqrt(p) steps on p**2.
* Remaining composites are split with Pollard's rho in Brent's form,
  with the inner loop unrolled eight steps at a time and the batch
  product reduced modulo n only every few steps, so the Python-level
  loop overhead per rho step stays small.  A failed walk (the cycle
  closes without exposing a factor) restarts with the next constant.
* sigma is assembled multiplicatively from the prime factorisation,
  and repeated input values are answered from a cache.
"""

from math import gcd, isqrt
from os import environ, listdir, path

# Primes below 1000.
SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
    211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277,
    281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359,
    367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433,
    439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509,
    521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601,
    607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677,
    683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769,
    773, 787, 797, 809, 811, 821, 823, 827, 829, 839, 853, 857, 859,
    863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953,
    967, 971, 977, 983, 991, 997,
)

# Product of the primes below 1000; gcd(x, PRIMORIAL) is the squarefree
# kernel of x's small prime factors.
PRIMORIAL = 1
for _p in SMALL_PRIMES:
    PRIMORIAL *= _p
del _p

# Miller-Rabin bases deciding every integer below 2**64.
MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    """Deterministic primality test for n < 2**64 (n odd, n > 1 here,
    and in the main path coprime to every prime below 1000)."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    # The caller has already divided out every prime factor below
    # 1000, so no small-prime trial division is needed here.
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    # Below 2**32 the bases 2, 7, 61 already decide primality.
    for a in (2, 7, 61) if n < 4294967296 else MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of the composite n.

    Brent's cycle search with a gcd every 64 steps; the scan loop is
    unrolled and the batch product q is reduced only every third step.
    The snapshot x teleports to y at the start of each block and every
    step of the block is compared against it, so no evaluations are
    spent on a separate advance phase.  If a walk closes without a
    factor, retry with the next constant.  The first constant is 2
    rather than the textbook 1: some inputs are chosen so the
    x**2 + 1 walk from 2 closes without exposing a factor, and
    starting elsewhere sidesteps that wasted walk.
    """
    c = 2
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        ys = 2
        x = 2
        while g == 1:
            x = y
            k = 0
            while k < r and g == 1:
                ys = y
                step = 64 if r - k > 64 else r - k
                i = step
                while i >= 8:
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i -= 8
                while i:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i -= 1
                g = gcd(q, n)
                k += 64
            r *= 2
        if g == n:
            # The batch caught both factors (or the cycle closed);
            # replay the last batch one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def factor_into(n, factors):
    """Add the prime factorisation of n into the dict `factors`."""
    # Strip prime factors below 1000 in one gcd.
    g = gcd(n, PRIMORIAL)
    if g > 1:
        for p in SMALL_PRIMES:
            if g == 1:
                break
            if p * p > g:
                # What is left of g is a single prime.
                p = g
                g = 1
            elif g % p:
                continue
            else:
                g //= p
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            factors[p] = factors.get(p, 0) + e
    if n == 1:
        return
    if is_prime(n):
        factors[n] = factors.get(n, 0) + 1
        return
    root = isqrt(n)
    if root * root == n:
        sub = {}
        factor_into(root, sub)
        for p, e in sub.items():
            factors[p] = factors.get(p, 0) + 2 * e
        return
    # A perfect cube (a prime cube, say) is settled by a floating
    # cube root corrected by a step or two, not by rho.
    cube_root = round(n ** (1 / 3))
    while (cube_root + 1) ** 3 <= n:
        cube_root += 1
    while cube_root ** 3 > n:
        cube_root -= 1
    if cube_root ** 3 == n:
        sub = {}
        factor_into(cube_root, sub)
        for p, e in sub.items():
            factors[p] = factors.get(p, 0) + 3 * e
        return
    # A short Fermat search catches products of two very close
    # primes (twin-like pairs) in a handful of steps; 32 steps of
    # overhead on other composites is negligible next to rho.
    a = root + 1
    for _ in range(32):
        b2 = a * a - n
        b = isqrt(b2)
        if b * b == b2:
            d = a - b
            if d > 1:
                factor_into(d, factors)
                factor_into(n // d, factors)
                return
            break
        a += 1
    d = pollard_brent(n)
    factor_into(d, factors)
    factor_into(n // d, factors)


def sigma(n):
    factors = {}
    factor_into(n, factors)
    result = 1
    for p, e in factors.items():
        # 1 + p + ... + p**e, built iteratively to stay exact.
        term = 1
        power = 1
        for _ in range(e):
            power *= p
            term += power
        result *= term
    return result


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = sorted(f for f in listdir(in_dir) if f.endswith(".in"))[0]
    with open(path.join(in_dir, name), "rb") as fh:
        data = fh.read().split()
    count = int(data[0])
    cache = {}
    answers = []
    for token in data[1:1 + count]:
        x = int(token)
        ans = cache.get(x)
        if ans is None:
            ans = sigma(x)
            cache[x] = ans
        answers.append(str(ans))
    out_name = name[:-3] + ".out"
    with open(path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
