"""stabmax

Softmax overflows when a logit is large. stabmax subtracts the max before the exp.

Standard library only. No network calls.
"""
import math

import sys

def softmax(xs):
    if not xs:
        raise ValueError("empty")
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


def softmax_rows(rows):
    if not rows or any(not row for row in rows):
        raise ValueError("empty")
    return [softmax(row) for row in rows]


def main():
    if len(sys.argv) > 1:
        try:
            xs = [float(a) for a in sys.argv[1:]]
            print(softmax(xs))
        except (ValueError, IndexError):
            sys.stderr.write("usage: python stabmax.py NUMBER ...\n")
            raise SystemExit(2)
        return

    print(softmax([1.0, 2.0, 3.0]))
    print(softmax([1000.0, 1000.0]))



if __name__ == "__main__":
    main()
