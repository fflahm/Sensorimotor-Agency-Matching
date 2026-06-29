# AGENTS.md

## Cursor Cloud specific instructions

This is a **headless Python research benchmark** (no web/server UI). The "application" is the
CLI evaluator `inference.py`, which runs a three-level (L1/L2/L3) self-awareness evaluation and
writes results to a timestamped directory under `--home` (`results.json`, `records.json`,
`params.json`, `obs/`, and log files). See `README.md` for full argument docs.

### What runs in this environment (default devex scope)
- `--env example` and `--env 2d` with `--model random` work fully (no GPU, no API key, no assets except `2d` non-abstract scenes).
- `--model random` is the offline baseline; it needs **no** API key. For a real MLLM, edit `api_key`/`base_url` in `generate.py` and pass `--model <name>` (requires outbound API access).

### Non-obvious caveats
- **Matplotlib is used only by `--env 2d`** (`envs/two_d.py`) and reads back the canvas via Agg. The VM has `DISPLAY=:1` set; force the headless backend with `MPLBACKEND=Agg` when running the `2d` env to avoid depending on an interactive backend.
- **`tasks/2d.json` uses Windows backslash paths** (e.g. `assets\\scenes_2d\\sea`) for the texture scenes (`one_piece`, `sea`). These fail on Linux with `FileNotFoundError` because the backslashes are treated as literal filename characters. The `abstract` scene (`dir: null`, generates primitive shapes) has no asset paths and works on Linux. The scene is chosen by `random.choice` seeded with `--seed`, so use a seed that selects `abstract` to run `2d` on Linux, e.g. `--seed 1`. (`--seed 42` selects the `sea` texture scene and will fail on Linux.)
- **Assets**: `python download.py` fetches `assets.zip` from the HF dataset `flahm/SensorimotorAgencyMatchingAssets` and extracts to `assets/` (git-ignored). It is idempotent (skips if `assets/` is non-empty). Only needed for non-abstract `2d` scenes and the `isaac` env; not needed for `example` or `2d` abstract.

### Out of scope in this environment
- `--env sc2` (RTS-Arena) needs a local **StarCraft II** game install plus the `Self_Test/` maps copied to `$SC2PATH/Maps/`. The Python deps (`pysc2`, `s2clientprotocol`) install fine, but the game binary is not present.
- `--env isaac` (Phys-3D) needs **NVIDIA Isaac Sim 4.5.0** and a GPU (`import isaacsim`). This VM has no GPU, so it cannot run here.

### Lint / test / build
- There is **no linter config and no automated test suite** in this repo. Use `python -m py_compile *.py envs/*.py` as a quick syntax/build sanity check.

### Quick run examples
```shell
MPLBACKEND=Agg python3 inference.py --home test --env example --model random --seed 42
MPLBACKEND=Agg python3 inference.py --home test --env 2d --model random --seed 1
```
