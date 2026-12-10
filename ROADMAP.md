# stabmax roadmap

Prepared before the code. v1 boxes are checked only after the tests pass.

## v1
- [x] Softmax overflows when a logit is large. stabmax subtracts the max before the exp.
- [x] `python stabmax.py` prints the worked example
- [x] `python -m unittest test_stabmax.py` passes

## Later
- [ ] Online softmax over a stream
- [ ] Row softmax for a matrix

## Not in this repository
- No model weights
- No network calls
- No third-party packages

