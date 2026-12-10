"""stabmax

Softmax overflows when a logit is large. stabmax subtracts the max before the exp.

Standard library only. No network calls.
"""
import math

def softmax(xs):
    if not xs:
        raise ValueError("empty")
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]

def main():
    print(softmax([1.0, 2.0, 3.0]))
    print(softmax([1000.0, 1000.0]))


if __name__ == "__main__":
    main()
