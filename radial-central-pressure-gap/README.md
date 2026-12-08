# Radial-to-central mean pressure gap from the radial waveform alone

Estimate continuously, in mmHg and with its uncertainty, how much invasive radial mean arterial pressure (MAP) underestimates central MAP in patients on vasopressors, using only the shape of the radial arterial waveform and no femoral line.

## The problem

In vasoplegic patients (liver transplantation, cardiac surgery, shock) the radial line can read lower than the aorta. In the literature reviewed, the mean MAP bias is 3 to 8 mmHg with tails above 10 to 18 mmHg, and it appears in about a third of cardiac operations with cardiopulmonary bypass. In liver transplantation femoral MAP exceeds radial MAP by 7.9 to 10.0 mmHg depending on the phase (Kim 2022). Putowski 2026 found a gradient above 11 mmHg in 18.4 % of 303 patients, associated with higher mortality (observational). A meta-analysis (Hasegawa 2024, 24 studies) gives a pooled difference of only 3.5 mmHg. The current answer is to place a femoral line (FERARI trial). No marketed monitor gives central MAP or the gradient continuously from the invasive radial line.

## Kill criterion

Gate 2, written on 2026-12-05 before any calculation.

Model: parametric aortic pressure, then a lossy two-segment arm transmission line (blood and wall viscosity, RC hand bed), then a second-order catheter, giving the radial wave at 500 Hz. Target: ΔMAP = aortic MAP − radial MAP. Radial MAP is observed; the other parameters are nuisances with their population range. Reference noise: 1 mmHg model error per sample on a 100 Hz grid, one beat. Optimistic variant: mean of 10 beats.

- Continue if, with the radial wave alone and nuisances in their physiological range, both hold at every operating point with ΔMAP between 2 and 20 mmHg:
  1. the Bayesian Cramér-Rao bound gives a standard deviation of ΔMAP of 2.5 mmHg or less (±5 mmHg at 95 %);
  2. no in-range combination of nuisances reproduces the radial wave of a case whose ΔMAP differs by 10 mmHg or more with an RMS residual below 1 mmHg.
- Reorient if that fails but a route that breaks the confusion passes (flush test with known natural frequency and damping, brachial cuff MAP, distal hand occlusion, a second peripheral wave), or if only the threshold separates (10 mmHg or more against 5 or less) and not the value.
- Abandon if neither the wave alone nor any of those routes separates 10 mmHg differences.

Comparators: do nothing (ΔMAP = 0), a generalised transfer function, and an adaptive tube-load transfer function.

## What was done

Simulation only; no patient data were used.

- `src/modelo.py`: linear model solved per heartbeat harmonic. Aorta: half-sine ejection into a three-element Windkessel plus a lower-body reflection. Arm: brachial and radial lossy lines, an elbow branch (ulnar and forearm) and a hand bed. Catheter: natural frequency 10 to 40 Hz, damping 0.1 to 1.0. Twenty parameters with physiological ranges. Nominal ΔMAP is 4.3 mmHg.
- `src/fase2_identificabilidad.py`: eight operating points (radial radius 1.3 mm with ΔMAP 2, 5, 10, 15; radial radius 1.0 mm with ΔMAP 5, 10, 15, 20). For each: the local Bayesian Cramér-Rao bound, and a global confusion search (constrained SLSQP, 8 starts) for an in-range case with ΔMAP 10 mmHg higher or lower whose radial wave is as close as possible. Repeated with the flush, cuff (6 mmHg error) and occlusion routes.
- `src/fase2_comparadores.py`: 20,000 training and 4,000 test cases drawn from the parameter prior, 1 mmHg noise, ridge and k-nearest-neighbour regressors as an approximation of the best a trained algorithm could do, against the comparators.
- `src/fase2_figuras.py`: plot of a confusable pair (ΔMAP 5 against 15 mmHg).

## Result

- Confusion, radial wave alone: at every operating point an in-range case with ΔMAP 10 mmHg away reproduces the radial wave with an RMS residual of 0.000 to 0.053 mmHg (criterion: at least 1 mmHg). With the catheter known (flush route), 0.001 to 0.091 mmHg. An independent audit that limited the population to ±1 SD still found pairs at 0.09 and 0.55 mmHg.
- Local bound, wave alone, one beat: 1.15 to 7.1 mmHg; above 2.5 mmHg at every point with ΔMAP of 10 mmHg or more.
- Population (ΔMAP mean 6.35, SD 5.18 mmHg; 18.4 % at 10 mmHg or more):

| Method | RMSE (mmHg) | RMSE if ΔMAP ≥ 10 |
|---|---|---|
| Do nothing / tube-load (DC gain 1) | 8.19 | 16.0 |
| Population constant | 5.18 | 10.31 |
| Generalised transfer function (DC gain 0.918) | 5.56 | 10.99 |
| Radial wave, best regressor | 4.00 | 7.27 |
| Wave + flush test | 4.04 | 7.37 |
| Wave + distal hand occlusion | 1.65 | 3.2 |

- Detection of ΔMAP ≥ 10 against ≤ 5 (threshold 7.5): sensitivity 0.74 and specificity 0.87 from the wave; 0.97 and 1.00 with occlusion.
- Occlusion route: bound below 1 mmHg at every point and confusion residuals of 0.70 to 3.65 mmHg. The audit added a MAP change of ±3 mmHg between the two non-simultaneous waves (error −2 to +2.8 mmHg) and a 20 % distal leak (−1.6 to −1.8 mmHg), which puts the expected error near 2.5 mmHg, the limit of the criterion.

## Verdict

Died at gate 2: the radial wave alone does not identify ΔMAP. Every operating point has an in-range case 10 mmHg away with a waveform residual of 0.053 mmHg or less (criterion: 1 mmHg or more), and the best trained regressor reaches an RMSE of 4.0 mmHg against 5.2 for a constant. The only route that broke the confusion, distal hand occlusion, lands near the 2.5 mmHg limit with realistic errors, was already published as a bedside test (Pauca 1994), and has no open dataset to test it.

## Lesson

The local Cramér-Rao bound gave an SD of 1.2 to 1.9 mmHg at low gradients and looked like a pass; the global confusion search showed the failure. The radial wave is the output of an unknown filter (the arm) driven by an unknown input (the aortic wave), a blind deconvolution, and the waveform shape cannot separate the two. Knowing the catheter filter did not help because the confounder was the input. Run a global confusion search with several starts as well as the local bound, and search prior art for the manoeuvre that breaks the confusion as well as for the main idea.

## Prior art

- Edwards Lifesciences EP2416701B1 (US20100268097A1), EP2393421B1, EP3571984B1: binary detection of central to peripheral decoupling from waveform features, without a value in mmHg.
- O'Rourke US5265011 (expired): central pressure from a peripheral wave by transfer function.
- Pauca, Wallenhaupt, Kon, Chest 1994;105:69-75, doi 10.1378/chest.105.1.69: wrist compression after cardiopulmonary bypass reduced the femoral or aortic to radial difference by 50 % in 40 patients.
- Pauca 2001 (Hypertension), Scolletta 2019 (BMC Anesthesiol): transfer functions on the invasive radial line in stable patients.
- Ferrario 2024 (IEEE EMBC): adaptive transfer function from the radial line in septic pigs; error rose from 3.5 to 12.3 mmHg after resuscitation.
- Jacquet-Lagrèze 2021 (J Intensive Care): brachial to radial gradient above 11 mmHg detects the femoral to radial gradient (AUC 0.93).
- SphygmoCor Mx (FDA K002742, 2001): aortic wave derived from a radial catheter.
- FERARI trial protocol, BMJ Open 2026, doi 10.1136/bmjopen-2025-111663.

## Reproduce

Python 3 with numpy, scipy and matplotlib. Fixed seeds. Outputs go to `outputs/`.

```
pip install numpy scipy matplotlib
python src/fase2_identificabilidad.py > outputs/log_identificabilidad.txt
python src/fase2_comparadores.py > outputs/log_comparadores.txt
python src/fase2_figuras.py
```

Runtimes on a desktop PC: `fase2_identificabilidad.py` about 20 minutes (1170 s, single process, measured while another job was running), `fase2_comparadores.py` about 80 s, `fase2_figuras.py` a few seconds. All three were rerun from this folder and match the reference outputs exactly. `fase2_figuras.py` reads one of the `.npy` parameter files written by `fase2_identificabilidad.py`; those files are not kept here and are ignored by git. `outputs/par_confundible.png` shows the confusable pair (aorta, observed radial wave, radial wave with the hand occluded); its labels are in Spanish. No data are used.

Output keys are in Spanish: "onda" = wave alone, "lavado" = flush test, "manguito" = cuff, "oclusion" = distal hand occlusion, "confusion_*" = minimum RMS residual in mmHg for the target ΔMAP, "bcrb_*" = local bound in mmHg, "nada_o_tubo_carga" = do nothing or tube-load, "constante" = population constant, "ftg" = generalised transfer function.
