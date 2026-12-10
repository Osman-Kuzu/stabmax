# stabmax

Softmax overflows when a logit is large. stabmax subtracts the max before the exp.

Field: Mathematics.

## Run

```
python stabmax.py
```

## Output from this machine

```
[0.09003057317038046, 0.24472847105479764, 0.6652409557748218]
[0.5, 0.5]
```

## Test

```
python -m unittest test_stabmax.py
```

Those tests passed before this commit.

## Limits

- Standard library only.
- No model weights and no network calls.
- Later items in ROADMAP.md are not implemented.

