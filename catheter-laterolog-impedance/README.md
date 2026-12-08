# Multi-depth impedance rings to detect perineural catheter tip withdrawal

A continuous peripheral nerve block catheter with four ring electrodes near the tip at unequal spacings, measuring tetrapolar apparent resistivity at several radial depths (as laterolog tools do in well logging) and comparing it with a baseline taken after placement, to tell whether the tip is still inside the local anaesthetic depot.

## The problem

Perineural catheters move after placement in 5 % to 73 % of cases depending on site and technique. In Abe 2022 (interscalene, 27 patients), 81.5 % of tips moved back, median 11 mm (3.5 to 20.5) at 24 h, with no change visible at the skin. In Nickl 2022 (popliteal sciatic, 140 patients), internal displacement over 3 days was 60 % with straight catheters and 14.3 % with coiled ones. In a cadaver study 27 % ended outside the compartment (Steffel 2017). In a home infusion series, 3 of 20 blocks ended early because of displacement and the connected pump gave no alarm (Nelson 2026). Today displacement is found with ultrasound and a bolus, or when pain returns.

## Kill criterion

Gate 2, written on 2026-12-06 before any calculation.

Model: axisymmetric finite volumes (insulating catheter, rings, fibrin sheath, depot, tissue). Observables: the three independent tetrapolar configurations of the four rings, normalised by calibration in a homogeneous medium. Reference noise: 1 % of each apparent resistivity; sensitivity at 0.5 %, 2 % and 5 %.

Classes: A (works), tip inside a fluid depot. B (fails): B1, tip withdrawn 5 to 20 mm with the depot ahead of it; B2, tip in tissue with diffuse infiltration and no depot; B3, leak along the track (fluid sheet along the catheter, small or no depot). Confounders swept over literature ranges: conductivity of fluid, tissue (fat and muscle) and sheath, sheath thickness, depot size, muscle anisotropy.

Test: global confusion. For each A to B pair, the minimum distance between classes in observable space over the whole confounder sweep, divided by the noise, computed in absolute mode and relative to the same patient's post-placement baseline.

- Continue if, in baseline-relative mode, every B class is separated from A by more than 3 times the reference noise in at least 95 % of confounder combinations, with a sheath up to 200 µm.
- Reorient if only some B classes separate, or only with the bolus mode, or only at 0.5 % noise.
- Abandon if neither with baseline nor with bolus is withdrawal (B1) separated from A by more than 3 times the noise in at least 95 % of combinations.

Added after the prior-art search, before the definitive run: a mandatory comparator with four equally spaced rings on the same segment (1, 4, 7 and 10 mm from the tip), the preferred layout of the closest prior art (Roche). If the unequal layout does not separate better than the equally spaced one (fraction with d > 3 and 5th percentile of distance for B1 and B2), the multi-depth element has no technical effect over that prior art, and this is reported as a failure even if the physics passes.

## What was done

- `src/model.py`: axisymmetric finite-volume solver, about 120,000 cells with a 10 µm step next to the catheter. Rings 0.5 mm wide at 1, 2.5, 5 and 10 mm from the tip of a 0.9 mm catheter.
- `src/verification.py`: point source against the analytical solution, homogeneous medium returns the exact conductivity (error < 0.01 %), mesh convergence 0.03 to 0.84 %.
- `src/phase2_identifiability.py`: 60 simulated patients (fat or muscle; depot as a sheet crossed by the catheter, "disk", or along it, "spin"). Per patient, 40 A' states (sheath 0 to 200 µm and 0.05 to 1.5 S/m, depot size ±40 %, fluid conductivity ±10 %, movement ±1 mm) and 10 states per B class. Distance from each B to the nearest A' of the same patient. The observable is asinh(ρa/2ρ0), because the dipole-dipole configuration can give negative apparent resistivity.
- The same test with the equally spaced layout; a local Bayesian Cramér-Rao bound for tip movement inside the depot (`src/phase2_bound.py`); a list of the confused withdrawals (`src/phase2_failures.py`); exploratory hard cases (`src/phase2_exploratory.py`).

## Result

Baseline-relative mode, 1 % noise: fraction of B states separated (d > 3) and 5th percentile of distance.

| Class | Unequal (1, 2.5, 5, 10 mm) | Equal (1, 4, 7, 10 mm) | Criterion |
|---|---|---|---|
| B1 withdrawal | 94.7 %, P5 2.9 | 94.5 %, P5 2.6 | ≥ 95 % |
| B2 infiltration | 98.8 %, P5 6.4 | 98.7 %, P5 7.7 | ≥ 95 % |
| B3 track leak | 98.3 %, P5 6.2 | 97.3 %, P5 4.1 | ≥ 95 % |

- B1 with the unequal layout: 98.5 % at 0.5 % noise, 91.7 % at 2 %, 85.5 % at 5 %. Fat 99.3 %, muscle 90.0 %; disk 100 %, spin 89.3 %.
- All 32 confused withdrawals are thin spindle depots (radial semi-axis 1 to 2 mm) along the catheter, 30 of them in muscle.
- Absolute mode (no baseline): B1 74.8 % with the unequal layout and 66.8 % with the equal one. This mode does not decide.
- The independent audit put a bootstrap interval of 89.5 to 99 % on B1 and a difference between layouts of +0.2 points (−1.5 to +1.3).

## Known limitations

Added on 2026-12-08 after a re-analysis of the stored results of the main run. The verdict does not change, but the 94.7 % should be read as an upper bound, not as "almost passed".

- **The unit is the patient.** The 32 confused withdrawals come from 5 of the 60 simulated patients (9, 9, 8, 4 and 2 states). Treating the 600 states as independent gives 92.6 to 96.2 %; the patient bootstrap gives 89 to 99 %. With this sample the test cannot tell 95 % from 90 %.
- **The sampled minimum has not converged.** Using 10, 20, 30 and 40 A' states per patient, B1 gives 97.4, 95.9, 95.4 and 94.7 %. It keeps falling as more states are added. The docstring of `phase2_identifiability.py` promises a local refinement for cases with d < 6, but it was never written. In the audit, a local search on 12 B1 cases with 3 < d < 8 cut the distance by 25 to 60 %, which would put B1 near 93 %.
- **The depot geometry is outside the documented ranges.** The spindle depots used a radial semi-axis of 1 to 6 mm, while the parameter notes gave 5 to 12 mm, and the disk geometry had no source. All confused withdrawals are spindles of 0.15 to 1.4 mL, against boluses of 20 to 40 mL. Correcting this would raise the separation. It is the only known limitation that would.
- **The tissue does not drift.** A blocked limb is vasodilated and warmer, and conductivity moves about 2 % per °C. A global ±5 % tissue factor drops B1 to 92.8 %.
- **The baseline-relative mode assumes the patient is known exactly.** A search over patients compatible with the baseline within noise was attempted and did not converge.
- **The model is axisymmetric.** A real depot is a sheet beside the nerve, with the catheter often at its edge. Nerve tissue, air bubbles, haematoma, compression of the depot by limb movement and oblique muscle fibres are not modelled. All of them would most likely lower the separation.
- **The 95 % threshold is conventional, not clinically derived.** It was fixed before any calculation, which is what matters for a kill test. But it counts confounder combinations, not patients, so it depends on the chosen mix: B1 is 99.3 % in fat and 90.0 % in muscle, 100 % for disks and 89.3 % for spindles. False alarms were not part of the criterion.

The patent verdict does not depend on any of these: both layouts were run on the same paired scenarios, and the unequal spacing gave no advantage.

## Verdict

Died at gate 2: withdrawal was separated in 94.7 % of cases (criterion 95 %), and four equally spaced rings, the prior-art layout, separated 94.5 %, so the unequal spacing that was the only new element gave no measurable advantage.

## Lesson

The quick prior-art search missed the closest reference because it sat in another catheter (subcutaneous insulin infusion), not in regional anaesthesia: for a catheter idea, search all infusion catheters. Compare the new element against the closest reference's layout early, with paired scenarios, before investing in fine physics. In baseline-relative mode almost all the information came from the baseline, not from the electrode geometry; an idea that works because of a baseline tends to be obvious against any sensor with a baseline.

## Prior art

- Roche US9504787B2 / EP2198778B1: subcutaneous insulin cannula with 3 to 10 rings that tracks the depot along the axis, the bolus transient and backflow, and alarms.
- Biotronik EP2364644B1 / US8965493: electrode pairs with different spacing on an implant housing, deep minus shallow signal for thoracic fluid.
- Boston Scientific US8401665 and Pacesetter US8670820: lead migration against a baseline.
- E-Z-EM US5964703 (expired): tetrapolar extravasation detection on the skin against a baseline.
- Conductance catheter (Gopakumaran 1997, Kassab 2018): ring pairs at different spacings in a vessel.
- ATTENTIV (Bo 2022): tip bioimpedance on a venous catheter to detect dislodgement.

## Reproduce

Python 3 with numpy and scipy. Run from this folder; outputs go to `outputs/`.

```
pip install numpy scipy
python src/verification.py
python src/phase2_bound.py
python src/phase2_identifiability.py 60 40 10 main
python src/phase2_identifiability.py 60 40 10 equal_spacing -1,-4,-7,-10
python src/phase2_failures.py
python src/phase2_exploratory.py
```

Arguments are patients, A' states, states per B class, tag and optional ring layout (mm). The two confusion runs use 6 processes and took about 18 minutes each (1082 s and 1076 s) on the original machine; they were not rerun here. `phase2_failures.py` needs the `.npy` file written by the main run, which is not kept here. `verification.py` takes about 25 s, `phase2_bound.py` about 50 s and `phase2_exploratory.py` about 13 minutes (6 processes, measured while another job was running); these three were rerun from this folder and `verification.py` and `phase2_exploratory.py` match the reference outputs (apart from the timing line). No data are used.

`outputs/bound.txt` is regenerated from the current code. The original project file gave 1.04 and 0.67 mm for the small-depot cases because it was computed before the sheath conductivity range was widened to 0.05 to 1.5 S/m; the current code gives 1.29 and 0.71 mm. The large-depot bounds (18.42 and 16.87 mm) are unchanged.

The docstring of `phase2_identifiability.py` mentions a refinement script (`phase2_refinement.py`) that was never written, so the minimum distances are sampled and the separation fractions are an upper bound. In the output, "relative" means baseline-relative.
