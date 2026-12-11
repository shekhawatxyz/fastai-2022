# ml-research

A Python package

## Development

```bash
uv pip install -e '.[dev]'
ship-test
```

## Versioning

Version lives in `ml_research/__init__.py` as `__version__`.
Bump it with:

```bash
ship-bump --part 2   # patch
ship-bump --part 1   # minor
ship-bump --part 0   # major
```

## Release

1) Ensure your GitHub issues are labeled (`breaking`, `enhancement`, `bug`).
2) Run:

```bash
ship-release
```
