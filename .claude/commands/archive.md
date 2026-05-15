# Archive

Snapshot current working files into `archive/` before a refactor.

## Usage
`/archive <files> -- <capability description>`

**Example**: `/archive benchmark.py translation_scorers.py -- multimodel judges and datasets`
**Example**: `/archive benchmark.py -- added rate limit workers`

---

## Steps

### 1. Parse $ARGUMENTS

Split on ` -- ` (space-dash-dash-space):
- Left side: space-separated file names (may omit directory prefix — assume `runners/` for `benchmark.py`, `scorers/` for `*_scorers.py`, etc.)
- Right side: capability description (used in the archive filename)

### 2. Resolve source paths

Map bare filenames to full paths:
- `benchmark.py` → `runners/benchmark.py`
- `*_scorers.py` → `scorers/*_scorers.py`
- `dataset_registry.py` → `generators/dataset_registry.py`
- `test_case_generator.py` → `generators/test_case_generator.py`
- `settings.py` → `config/settings.py`

### 3. Compute versioned archive names

For each file, scan `archive/` to find the highest existing `_vN` suffix for that base module name.
Increment: if `benchmark_multimodel_v1.py` exists, next is `_v2`.

Naming convention: `<module>_<capability-kebab-case>_v<N>.py`

Example:
- Source: `runners/benchmark.py`, capability: "multimodel judges and datasets"
- Archive name: `benchmark_multimodel-judges-and-datasets_v1.py`

### 4. Present cp commands

```bash
cp "runners/benchmark.py" "archive/benchmark_<capability>_v<N>.py"
```

Show all cp commands together. Ask: "Archive these files?"

### 5. Execute on confirmation

Run each cp command. Confirm:
```
Archived:
  runners/benchmark.py → archive/benchmark_<capability>_v<N>.py
  ...
```

## Notes
- Archive before significant refactors, not after
- The archive is for reproducibility — if a future session breaks something, the archive has the last working version
- Never delete from archive/
