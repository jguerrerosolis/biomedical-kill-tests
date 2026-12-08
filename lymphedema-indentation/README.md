# Two-radius indentation to separate fluid from fat and fibrosis in lymphedema

Indent the limb with two flat punches of different radius and use the ratio of the two relaxation times to tell fluid-dominated subcutaneous tissue from fat or fibrosis.

## The problem

In lymphedema, the share of fluid, fat and fibrosis in the swollen limb guides surgery: liposuction when fat predominates, lymphaticovenous anastomosis when there is no fibrosis. Bedside measurements give total limb volume only. Separating the components currently needs MRI or ultrasound with elastography ([PMC10389392](https://pmc.ncbi.nlm.nih.gov/articles/PMC10389392), [PMC7225501](https://pmc.ncbi.nlm.nih.gov/articles/PMC7225501)).

The physical idea: the poroelastic relaxation time scales with the square of the indenter radius (τ ∝ a²/D), while a viscoelastic relaxation time does not depend on contact size. This scaling has been shown in gels and in membranes measured by atomic force microscopy ([arXiv 1811.11110](https://arxiv.org/pdf/1811.11110)). With radii of 2.5 and 5 mm, a purely poroelastic tissue should give a time-scale factor s close to 4, and a viscoelastic one s close to 1.

## Kill criterion

Written in the docstring of `src/gate_two_radii.py` before running.

- G1: AUC of log s (fluid class against the rest) ≥ 0.85, continue; < 0.75, dies; in between, inconclusive.
- G2 (added information over a single indenter, the prior art): the AUC of log s must exceed by at least 0.10 the best of four single-radius comparators, each taken in its best direction: relaxation at 300 s, y(300), and half-relaxation time, t50, for each radius. If it does not, the idea dies even if it passes G1.
- Descriptive: median s per class.

## What was done

- `src/fe_pore.py`: axisymmetric finite elements for linear Biot poroelasticity with one-term Prony deviatoric viscoelasticity (Taylor-Hood triangles), rigid frictionless flat punch, held indentation.
- `src/verify.py` checks the code against theory. Values: F0/F∞ = 1.42 against 1.40 for a homogeneous poroelastic half-space, time ratio 3.6 against about 4 between the two radii, and the same t50 for both radii in a viscoelastic medium.
- `src/gate_two_radii.py` is the gate. Layered limb: skin 1.5 to 3 mm, subcutaneous tissue 5 to 15 mm, muscle 20 mm on rigid impermeable bone, impermeable surface, 0.5 mm indentation held for 300 s. Four subcutaneous classes (fluid, fat, fibrosis, normal), 30 limbs each, with permeability, shear modulus and viscous fraction drawn per class and skin and muscle properties varying between people.
- Simulated measurement for both radii: sampling at 1 Hz to 300 s, white noise of 0.5 % of F(0.5 s), random linear drift with SD 1 % at 300 s, smoothing by a non-negative sum of exponentials. The index s (0.25 to 10) is the factor that best overlays the 5 mm curve on the time-rescaled 2.5 mm curve.
- Two exploratory scripts, run after the gate, look for the cause.

## Result

| Quantity | Value |
|---|---|
| AUC of log s, fluid against the rest | 0.569 |
| Median s: fluid, fat, fibrosis, normal | 1.10, 0.99, 1.04, 1.00 |
| Best single-radius comparator (y(300), a = 2.5 mm) | 0.719 |
| Other comparators: y(300) at 5 mm, t50 at 2.5 mm, t50 at 5 mm | 0.675, 0.523, 0.555 |

Exploratory, fixed fluid-rich subcutaneous tissue (`output_exploratory_skin.txt`): s = 3.74 when the skin is as soft as the subcutaneous layer, 1.68 with 5 kPa skin, 1.31 with 30 kPa skin and 1.22 with viscoelastic 30 kPa skin. With larger radii of 8 and 16 mm (`output_exploratory_radii.txt`), s = 1.08 to 1.09 for fluid and 0.90 to 0.94 for fat.

## Verdict

Dies at G1 and G2: the AUC of log s is 0.57 (kill threshold 0.75), and the best single-radius comparator reaches 0.72, so the second radius adds no information.

## Lesson

The skin is 10 to 50 times stiffer than the subcutaneous tissue and spreads the load like a plate, so the drainage length is set by the skin and the indenter radius stops mattering. With larger radii the viscoelastic relaxations of skin and muscle dominate. A scaling law shown in homogeneous gels or with atomic force microscopy does not survive a stiff surface layer; any surface mechanical measurement on skin has to model that layer before relying on contact geometry.

## Prior art

- Scaling of poroelastic relaxation with contact size in gels: [arXiv 1811.11110](https://arxiv.org/pdf/1811.11110).
- [US8425433](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8425433) (UMass): recovery half-time with a single indenter.
- Kaczmarek 2021: in vivo subcutaneous permeability with a poroelastic model, warning that the skin contaminates the measurement.
- A smartphone-based indenter for pitting edema (IEEE Sensors).

## Reproduce

Requires Python 3 with NumPy and SciPy (tested with Python 3.15, NumPy 2.5.5, SciPy 1.18.1). Run from this folder:

```
python src/verify.py
python src/exploratory_skin.py
python src/exploratory_large_radii.py
python src/gate_two_radii.py        # optional argument: limbs per class (default 30)
```

Each of the first three scripts took under 2 minutes on a desktop PC (about 105 s each with seven scripts running in parallel). The gate takes about 15 minutes (925 s in the original run) and writes `outputs/gate_results.csv`. Reference outputs are in `outputs/`; `output_verify.txt` was generated when the entry was assembled and matches the values above. Printed text was in Spanish in the original runs; the reference outputs were translated afterwards and the numbers are unchanged.
