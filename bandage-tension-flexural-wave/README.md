# Compression bandage pressure from flexural wave speed

Estimate the pressure under a compression bandage already applied to the leg by measuring the phase velocity of a flexural wave along the bandage at several frequencies, inverting a dispersion model that includes the tissue underneath, and converting tension to pressure with Laplace's law.

## The problem

Compression for venous leg ulcers targets about 40 mmHg at the ankle (B1 point) with a strong bandage, but achieved pressures range from 15 to 60 mmHg. The literature review found that experienced nurses hit the target in 15 % or fewer of applications (Zarchi et al. 2014). Today the only check is a pressure sensor slid between bandage and skin (PicoPress, Kikuhime, FeelTect). The classic wave method for fabric tension, F = V²·D (Owens Corning), assumes a free fabric and ignores the leg.

## Kill criterion

Gate 2, written on 2026-12-06 before any calculation.

Model: exact elastodynamic dispersion of a tensioned membrane with bending stiffness on a nearly incompressible viscoelastic layer of finite thickness over rigid bone. Complex wavenumber roots give phase velocity and attenuation, including leakage into tissue.

Observables: phase velocity at two or three frequencies in 0.2 to 5 kHz, between receivers 1 to 3 cm apart. Reference noise 2 % per velocity (sensitivity 1 % and 5 %). Confounders swept: tissue shear modulus 3 to 30 kPa and its viscosity, tissue thickness over bone, bandage mass and bending stiffness, limb radius, number of layers.

Estimators compared on paired scenarios: (A) reference, the free-fabric formula at one frequency with a single calibration (a factor that absorbs tissue mass); (B) the invention, model inversion with tissue at two or three frequencies.

1. Measurability. Abandon if in no band of 0.2 to 5 kHz the wave loses less than 20 dB over 3 cm in at least 80 % of parameter combinations with pressure 20 to 60 mmHg.
2. Identifiability and technical effect.
   - Continue if (B) estimates pressure within ±5 mmHg in 95 % of combinations at the reference noise, and its 95th percentile error is at most half that of (A).
   - Reorient if (B) only reaches ±10 mmHg (low, in range or high relative to 30 to 50 mmHg), or only at 1 % noise, or only in a subset of legs.
   - Abandon if (A) already gives ±5 mmHg in 95 %, or if (B) does not halve the error of (A).

The Laplace step (tension to pressure) is reported separately, since its error is common to any tension-measuring method.

## What was done

- `src/modelo.py`: plane-strain dispersion of the membrane on a Kelvin-Voigt layer over bone, with slip or bonded contact. Checked against the Rayleigh speed (0.9553 cs), the quasi-static limit 2Gk − ρω²/k and the fluid added mass ρ/k. The root agrees with the full field of a line force between receivers at 1 and 3 cm (median difference 0.2 to 0.3 %).
- Measurement band: below about 500 Hz the wave is under its cut-off over thin tissue or mixes with other modes over thick tissue; above 1.5 kHz tissue viscosity kills it. Frequencies 700, 1000 and 1400 Hz were fixed before any identifiability result.
- `src/fase2_puerta.py`: brute-force global confusion. A table of 2,000,000 prior draws and 3,000 independent test cases. Ranges: pressure 20 to 60 mmHg, radius 3.5 to 6.5 cm, bandage mass 0.3 to 2 kg/m², bending stiffness 1e-7 to 1e-4 N·m, tissue shear modulus 2 to 40 kPa, viscosity 0.3 to 3 Pa·s, thickness over bone 2 to 40 mm, contact slip or bonded.
- (B) is the exact posterior mean (noise-free table, Gaussian kernel equal to the noise, 3,000 nearest neighbours). (A) is T = (μ1·m̂ + μ0)·c² + b, least squares on the table, best of the three frequencies.
- Deciding scenario, fixed before the run: known bandage kit (mass known to ±25 %, bending stiffness to ±50 %), 2 % velocity noise.
- `src/fase2_exploratorio_atenuacion.py`: exploratory, written after the main run. Adds measured attenuation as an observable.

## Result

| | Criterion | Result |
|---|---|---|
| Measurability: some frequency with < 20 dB over 3 cm | ≥ 80 % | 95.7 % |
| All three frequencies measurable | (informative) | 63.1 % (n = 1892 test cases enter step 2) |
| (B) within ±5 mmHg (kit, 2 %) | ≥ 95 % | 66.6 % (±10 mmHg: 91.1 %) |
| P95 of error, (B) against (A) | (B) ≤ (A)/2 | 12.0 against 14.3 mmHg (ratio 0.84) |

- Noise 1 %: (B) 68.4 %, ratio 0.80. Noise 5 %: 56.4 %, ratio 0.90. Mass and bending stiffness unknown: 49.3 %, ratio 0.96.
- Subgroups (kit, 2 %): ratio between 0.77 and 0.92 in all of them.
- Independent audit: with the exact posterior on 1.26 million points, posterior mean, median and maximum a posteriori give 66.9 to 67.9 %. The median half-width of the 95 % posterior interval is 10.9 mmHg.
- Exploratory, with attenuation at 5 to 20 % noise: (B) stays at 66.6 to 67.9 % (P95 about 12 mmHg).

## Verdict

Died at gate 2: the wave is measurable (95.7 %, criterion 80 %), but the tissue model estimates pressure within ±5 mmHg in only 66.6 % of legs (criterion 95 %), and its P95 error is 0.84 times that of the calibrated free-fabric formula (criterion 0.5 or less), which meets the written abandon branch.

## Lesson

A one-page quasi-static model (added mass) was too optimistic. It missed that tissue viscosity kills the wave above about 1.5 kHz and that cut-off and mode mixing spoil it below about 500 Hz. The usable band was only a factor of 2, and in that band dispersion does not separate bandage tension from tissue stiffness. For a wave sensor on soft tissue, compute the usable band with viscosity first, then ask whether the separation fits in it. The early warning in the pilot was that lowering the noise did not lower the error, which points to structural confusion. A table-based posterior estimator should always report its effective sample size: a small pilot table in 7 dimensions (about 20 effective points) gave larger errors with more information.

## Prior art

- Owens Corning US4441367 (expired): tension of a free fabric from wave speed, F = V²·D.
- US Navy US12270721B1 and US12209960B1: membrane and cable tension from transverse wave speed with a fixed added water mass.
- Apple US10206623B2: watch strap tightness from vibration through the strap or wrist.
- Mayo Foundation US9044192B2: multi-frequency surface wave dispersion for tissue stiffness.
- Elwha US10791929B2 (expired): Laplace with layers and curvature, alerts and tracking over time.
- Martin et al. 2018: shear wave tensiometry of tendons through the skin.
- Sub-bandage pressure sensors: PicoPress, Kikuhime, FeelTect.

## Reproduce

Python 3 with numpy and scipy. Run from this folder; outputs go to `outputs/`. Fixed seeds.

```
pip install numpy scipy
python src/fase2_puerta.py 2000000 3000 definitiva
python src/fase2_exploratorio_atenuacion.py > outputs/exploratorio_atenuacion.txt
```

`fase2_puerta.py` with these arguments took about 23 minutes (1402 s) on the original machine and writes `outputs/puerta_definitiva_resumen.txt` plus a `.npy` file that is not kept here. It was not rerun for this repository. `fase2_exploratorio_atenuacion.py` uses a 500,000-row table and takes about 7 minutes (410 s); it was rerun from this folder and matches the reference output exactly. No data are used.

Output labels are in Spanish: "vale en" = valid in, "pérdida mediana" = median loss, "sesgo" = bias, "kit" = known bandage kit, "nada" = mass and bending stiffness unknown, "deslizante"/"adherido" = slip/bonded contact. In the subgroup lines, G is printed in Pa and h in m despite the unit labels, and the A frequency and ESS columns are placeholders.
