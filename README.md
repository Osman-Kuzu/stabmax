# stabmax

Softmax that subtracts the max before the exp, so large logits do not overflow.

```python
import stabmax

stabmax.softmax([1.0, 2.0, 3.0])
# [0.09003057317038046, 0.24472847105479764, 0.6652409557748218]

stabmax.softmax([1000.0, 1000.0])  # [0.5, 0.5]
```

`python stabmax.py` prints both of those.

## What it does

`exp(x - max(x))` for each logit, then divide by the sum. The output sums to 1 and stays in the same order as the input. Equal logits give equal probabilities, including the `[1000, 1000]` case that would be `inf / inf` without the shift.

An empty list raises `ValueError`.

## Run the tests

```
python -m unittest test_stabmax.py
```

The tests check the sum, the order of `[1, 2, 3]`, the large-logit tie, and the empty input. They do not pin the long floats from the demo.

## Limits

One vector. No online softmax over a stream and no row softmax for a matrix. Both are unchecked in `ROADMAP.md`. Standard library only.

MIT.
## Arguments

```
python stabmax.py 1 2 3
```

```
[0.09003057317038046, 0.24472847105479764, 0.6652409557748218]
```

No arguments still prints both examples above.

`softmax_rows` runs that softmax on each row. `[[1000, 1000]]` comes back as `[[0.5, 0.5]]`.
