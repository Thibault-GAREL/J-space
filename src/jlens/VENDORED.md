# Vendored copy of jlens

Copied from [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) at commit
`581d398613e5602a5af361e1c34d3a92ea82ba8e`, under the Apache License 2.0 (see `LICENSE`).
Copyright 2026 Anthropic PBC.

Changes made here:

- imports turned relative (`from jlens.hooks import` became `from .hooks import`), so the
  package lives inside `src/` and ships in the Kaggle bundle with no `pip install`
- `vis.py`, `examples.py` and the `data/` folder left out, they are not used
- `tests/tiny.py` copied as `tiny.py`, it is the tiny model of the local smoke test

Nothing else is modified. The upstream repository says it is a reference implementation,
not maintained.
