# biomedical-kill-tests

Ten ideas for medical devices and measurements, each tested against a pass/fail criterion written before the analysis,
and all ten failed. Each folder has the idea, the criterion, the code, the reference output and what the failure
taught.

Most of these took between an hour and a few days of modelling. The point of a kill test is to find the reason an idea
cannot work before spending months on it, so the criterion is fixed first and the script reports a literal decision.
When the result fell between "continue" and "dies", the entry says so.

| Idea | Died because | Effort |
|---|---|---|
| [Radial-to-central mean pressure gap](radial-central-pressure-gap/) from the radial waveform alone | Cases 10 mmHg apart produce waveforms that differ by 0.053 mmHg or less, so the gap is not identifiable | Identifiability study, 3 scripts |
| [Multi-depth impedance rings](catheter-laterolog-impedance/) to detect perineural catheter withdrawal, borrowed from well-logging laterolog tools | Withdrawal separated in 94.7 % of cases (95 % required), and equally spaced rings, the known layout, did as well | Axisymmetric finite-volume model, 6 scripts |
| [Compression bandage pressure](bandage-tension-flexural-wave/) from flexural wave speed | The wave is measurable, but tissue under the bandage leaves pressure within ±5 mmHg in only 66.6 % of legs | Dispersion model, 2 million simulated legs |
| [Preterm evaporative water loss](incubator-water-loss/) from the incubator vapour balance | The infant's evaporation is 6.5 % of the water leaving with the air, below the resolution of commercial humidity sensors | One script |
| [Bladder volume during irrigation](bladder-tracer/) from a tracer residence curve | 51.0 % of scenarios within tolerance (80 % required) | One script |
| [Postpartum uterine firmness](uterine-firmness-indentation/) from multi-radius indentation | Wall and uterus cannot be separated at realistic noise: 46.1 % of cases within ±30 % (80 % required) | Hankel-transform contact model |
| [Acoustic mouthpiece](acoustic-spirometry-mouthpiece/) to check lip seal in home spirometry | The open flowmeter short-circuits the source: 28 % sensitivity for a 10 mm² leak | Lossy transmission-line airway model |
| [Two-radius indentation in lymphedema](lymphedema-indentation/) to separate fluid from fat and fibrosis | AUC 0.57 (0.75 required), below a single-radius comparator | Poroviscoelastic finite elements |
| [Levodopa precipitation](foslevodopa-infusion-plume/) around a subcutaneous foslevodopa infusion | With saturable conversion, local levodopa stays far below its solubility | Diffusion and kinetics model |
| [Thermodilution correction](thermodilution-tricuspid-regurgitation/) for tricuspid regurgitation | Inconclusive at the gate; the model did not reproduce the clinical bias it was meant to correct | Two-chamber model |

## Structure of an entry

```
<idea>/
  README.md   problem, kill criterion, what was done, result, verdict, lesson, prior art, how to reproduce
  src/        the scripts, unchanged except for output paths
  outputs/    reference outputs that show the verdict numbers
```

The scripts and their outputs are in Spanish, as they were written; each README explains the labels. No dataset is
included. Where an entry used open data, its README says where to get it.

## Running

Python 3.10 or later with NumPy and SciPy (Matplotlib for the figures):

```
pip install numpy scipy matplotlib
cd <idea>
python src/<script>.py
```

Each README gives the approximate runtime. Some gate runs take 15 to 25 minutes; the reference outputs are there so
they need not be rerun to check a number.

## Lessons that repeat

- Several ideas failed on identifiability: two different states of the patient produce the same signal at the sensor.
  A two-parameter model run before touching data would have shown it.
- New geometry often adds nothing. In two entries the new element (unequal ring spacing, a second indentation radius)
  did no better than the layout already known.
- A correction needs an error to correct. Check that the model reproduces the clinical error before designing the fix.

## Licence

Code under the MIT licence (see `LICENSE`). Text and figures under CC BY 4.0.
