# Clean vs shuffled-label shear alignment experiment

Tests whether training changes the coupling between an input and its shear-perturbed neighbours differently for clean and shuffled labels, with a 95% interval across independent training pairs.

## Layout

| Path | Job |
|---|---|
| `notebooks/experiment.ipynb` | Main entry point: tests, pilot, freeze, confirmatory run, analysis, figures |
| `configs/pilot.yaml`, `configs/confirm.yaml` | Every setting; the pilot fills in `confirm.yaml` |
| `src/data.py` | MNIST-1D generator with recipe record and replay, standardisation, anchors |
| `src/neighbours.py` | Shear, scale and shift neighbours; matched smooth and white-noise controls |
| `src/model.py` | MLP, seeded initialisation, seed streams |
| `src/train.py` | Training loop, stopping rule, checkpoints, logs |
| `src/kernel.py` | Closed-form cross kernel, K and S, autodiff reference |
| `src/measure.py` | S for every anchor, step and direction |
| `src/analysis.py` | A, effects, intervals, secondary analyses |
| `src/figures.py` | Figures from analysis outputs only |
| `src/exploratory.py` | Post-hoc fixed-direction analysis on saved checkpoints (notebook section 9) |
| `src/mechanism.py` | Post-hoc mechanism analysis: decomposition, unit alignment, prediction flips (notebook section 10) |
| `src/pipeline.py` | Stages, pilot, freeze, confirmatory run |
| `tests/` | The validation tests |
| `scripts/` | `run_pilot.py`, `run_confirm.py`, `analyse.py <run folder>`, `add_csv_copies.py <run folder>` |

## Notes on interpretation

- The generator replays the MNIST-1D library bit for bit (tested against `mnist1d` when it is installed). Shear changes add to the shear coefficient, which the generator draws uniformly in ±0.375.
- Shift neighbours add whole generator units to the recorded translation, wrapping around the 72-sample signal.
- Clean networks continue training past L* until U_c so the `common` checkpoint exists for both conditions. `final` is saved the first time L* is reached.
- The primary analysis uses pairs where both networks reached L*. The count left out is reported.
- An interval entirely below 0 is reported as an opposite-sign effect rather than inconclusive.
- Not implemented: the infinite-width S curve at initialisation and the coherence decomposition.
- The protocol freeze is enforced by hashes of the frozen values and of `src/`, stored in `confirm.yaml` by the pilot.

Run `python -m pytest tests` from this folder to run the tests.
