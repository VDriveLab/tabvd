# Development

```bash
git clone https://github.com/VDriveLab/tabvd.git && cd tabvd
pip install -e ".[dev]"
pytest                 # a tiny random network, no download; a few minutes on the CPU
ruff check src tests
TABVD_WEIGHTS=/path/to/tabvd-small-v1.0.safetensors pytest tests/test_released.py   # the released model, small tables
```

The extra `dev` installs structured-data-models and pandas for one test file, `tests/test_sdm_parity.py`, which compares
the recipes with structured-data-models and is skipped without them.
