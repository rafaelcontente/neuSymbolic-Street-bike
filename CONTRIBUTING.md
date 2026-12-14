# Contributing

Thanks for your interest! This project values **honest, reproducible results** over impressive ones. Negative results and found counterexamples are contributions too.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install mujoco gymnasium numpy matplotlib torch snntorch stable-baselines3 pybind11 pytest
python setup.py build_ext --inplace
python -m pytest tests -q
```

All tests must pass before you open a pull request.

## Ground rules

1. **Report seeds** with every result, and pin versions (`pip freeze`).
2. **Include confidence intervals** (Wilson 95%) for fall/failure rates.
3. **Don't overclaim.** "No counterexample found" is not "proven safe". State the envelope you tested.
4. **Update the docs** when behaviour changes: `README.md`, `docs/MODEL_CARD.md`, `docs/HAZARD_LOG.md` and `spec/requirements.md` where relevant.
5. **Add a test** for any new physics, shield or environment behaviour.

## Good first contributions

- A new baseline controller (LQR, MPC, other PD gains) evaluated under the same shield
- A new disturbance model (sensor noise, actuator delay, ramp or sinusoidal gusts)
- An additional STL specification (steering-rate or lean-rate bounds)
- Benchmark or plotting scripts that read from `audit/`
- Comparison of the model against the Meijaard 2007 benchmark
- Documentation, screenshots and a demo GIF

## Reporting a counterexample

Open an issue with:
- the commit hash
- the archived file from `audit/counterexamples/` (or the seed and parameters)
- the output of `python src/falsify.py --replay <file>`

## Pull requests

- Keep PRs focused: one change, one purpose.
- Describe what you tested and how to reproduce it.
- CI (`pytest`) must be green.

By contributing, you agree your contributions are released under the project's MIT License.
