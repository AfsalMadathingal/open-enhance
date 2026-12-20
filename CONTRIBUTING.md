# Contributing to Open Enhance

Thanks for helping. This guide covers how to set up, what we are looking for, and how to get a change merged.

## Ways to contribute
- **Bug reports:** open an issue with steps to reproduce, your OS and hardware (CPU/MPS/CUDA), the engine used, and the server log. Please don't attach private recordings; a short clip you're happy to share is best.
- **New engines:** add a speech enhancement, dereverb or separation model (see below).
- **Quality and speed:** benchmarks, chunking or memory improvements, better post-FX.
- **Frontend:** UX, accessibility, translations. The UI is plain HTML and ES modules in `web/`, with no build step.
- **Docs:** setup guides, deployment recipes (reverse proxy, GPU hosts), FAQs.

## Development setup
```bash
git clone https://github.com/AfsalMadathingal/open-enhance.git && cd open-enhance
uv sync                                    # Python 3.11 env with all deps
uv run python scripts/download_models.py   # model weights (~1 GB)
uv run python scripts/make_samples.py      # synthetic test clips into samples/
uv run python -m server.app                # http://localhost:8000
uv run pytest -q                           # tests (use the classic engine, fast)
```
Frontend only: `python web/dev/mock_server.py` serves the UI against a mock API.

## Project layout
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the HTTP API, stems and mix formula. Engines live in `server/app/engines/`.

## Adding an engine
1. Create `server/app/engines/<name>.py` exposing `ENHANCER` (subclass of `Enhancer` in `base.py`) or `SEPARATOR`.
2. Keep `available()` cheap (use `importlib.util.find_spec`, don't import torch at module import), load weights lazily in `load(device)`, and chunk long inputs with bounded memory.
3. Register it in `ENHANCER_MODULES` in `engines/__init__.py`.
4. Add weights to `scripts/download_models.py` and a row to `docs/ENGINES.md` (license, speed, memory, DNSMOS on the sample clips via `scripts/bench_engines.py`).
5. **Licenses:** only add models whose code *and* weights allow redistribution and use. State clearly when something is non-commercial. Vendored code must keep its LICENSE file and a `VENDORED.md` listing changes.

## Pull requests
- One focused change per PR. Describe what changed and how you tested it (commands and output; before/after clips or metrics for audio changes).
- `uv run pytest -q` must pass. Add tests for new backend behaviour.
- Keep the code style consistent: type hints, small functions, no new heavy dependencies without discussion. Open an issue first for big changes.
- Don't commit audio files, model weights, `data/` or secrets.
- By contributing you agree that your contribution is licensed under the project's MIT License.

## Commit messages
Use short imperative subjects, for example "Add MP-SENet engine" or "Fix stem alignment for 44.1 kHz input".

## Code of Conduct
This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). Be kind and constructive.
