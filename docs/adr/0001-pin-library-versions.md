# Pin the library versions that produce the results

The same code with the same seeds gives different results on newer libraries, while all the tests still pass. In `voa/experiments/example.yaml`, world 0 with VOA gives J = 455 on numpy 1.21.5, scipy 1.8.0 and matplotlib 3.5.1, and J = 361 on numpy 2.2.6, scipy 1.15.3 and matplotlib 3.10.9 (2026-12-31). We didn't check which of the three causes it, so `requirements.txt` pins all of them to the versions the existing results were made with, which are also the ones Ubuntu 22.04 ships. `pomdp-py` is pinned because it runs the planners' search.

PyYAML is the exception, with a range: 5.4.1, which Ubuntu ships, no longer installs in a clean environment, and 6.0.5 gives the same J in every episode of `example.yaml`.

## Considered Options

- **Always use the newest versions:** every new install could change J, and results from different machines couldn't be compared.
- **Upgrade once, now:** the results already saved in `voa/results/` could no longer be repeated.

## Consequences

Upgrading a pinned library means running the baseline again. Never do it in the middle of a comparison.
