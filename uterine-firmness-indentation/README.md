# Postpartum uterine firmness from multi-radius indentation

Detect uterine atony after birth by measuring uterine firmness continuously through the abdomen with a belt that indents with several radii; comparing the radii is meant to separate the abdominal wall from the uterus.

## The problem

The aim was a monitor usable in every woman after birth, giving a continuous firmness trend and a softening alarm. A firmness signal measured through the abdominal wall has two confounders: wall thickness (1 to 4 cm, more with obesity) and wall stiffness. Myometrium measured by elastography is soft (2.8 to 11 kPa); the contrast between a firm and an atonic uterus in kPa is not known. An external tocodynamometer already reads relative hardness during contractions with a single sensor, so a single-radius trend has prior art. The multi-radius inversion (layer and substrate) was the new element.

## Kill criterion

Written before any calculation.

Model: rigid frictionless flat punch on an elastic layer (abdominal wall: E1, h) bonded to a half-space (uterus: E2). Poisson ratio 0.49. Stiffness K(a) for each radius a.

Population (N = 2000): h uniform 1 to 4 cm; E1 log-uniform 1 to 10 kPa (fat and fascia, order of magnitude, conservative); E2 log-uniform 2 to 80 kPa (soft myometrium up to about 10 times stiffer when contracted).

Measurement: K at radii 0.5, 1.5 and 2.5 cm, each with 5 % Gaussian multiplicative noise.

Multi-radius estimator: least squares in log scale for (E1, h, E2) on a precomputed table. Single-radius comparator (2.5 cm): E2 estimated assuming E1 and h at the population mean. Criterion: fraction of cases with estimated E2 within ±30 %.

- Continue if the multi-radius estimator gives ≥ 80 % within ±30 % with 5 % noise over the whole h range, and the single radius gives ≤ 50 %, so the multi-radius step is needed.
- Reorient if ≥ 80 % is reached only with h ≤ 2.5 cm or with 2 % noise, or if a single radius also reaches 80 % (the multi-radius step would then add nothing).
- Abandon otherwise.

Informative: 10 % noise; h from 4 to 6 cm; single-radius trend in the same patient when E2 halves.

## What was done

`src/modelo.py` solves the layer on half-space problem in Hankel space (Love solution, a 6×6 system per wavenumber) with the punch pressure discretised into rings. `src/verifica.py` checks it against known limits: equal layer and substrate match Boussinesq exactly; homogeneous punch stiffness is exact to 0.03 % with 30 rings; a thin layer tends to E2/E1 within 3 % and a thick layer to 1; at low contrast (ratio 1.2) it matches Gao (1992) within 0.6 %. `src/puerta2.py` builds the table g(h/a, E2/E1), simulates the population and runs both estimators. `src/control_sin_ruido.py` reruns the estimator without noise and at 1 % noise.

## Result

| Case | Multi-radius within ±30 % | Single radius |
|---|---|---|
| 5 % noise, h 1 to 4 cm | 46.1 % | 23.8 % |
| 5 % noise, h ≤ 2.5 cm | 56.4 % | |
| 2 % noise | 66.1 % | |
| 1 % noise (control) | 77.8 % | |
| No noise (control) | 100 % | 24.2 % |

By E2 range (multi-radius, 5 % noise): 71.6 % for 2 to 8 kPa, 39.6 % for 8 to 30 kPa, 20.3 % for 30 to 80 kPa. The firm uterus is the one measured worst. Median relative error of E2: 34 %. Informative: 35.1 % at 10 % noise; 30.2 % with h of 4 to 6 cm.

Single-radius trend: halving E2 changes K at 2.5 cm by a median of 39 % (P10 11 %, P90 69 %; 26 % with h > 3 cm). This is detectable against 5 % noise, but it is what a tocodynamometer already does.

## Verdict

Died at gate 2: the multi-radius estimator put 46.1 % of cases within ±30 % at 5 % noise against the 80 % required, and none of the reorient conditions held (56.4 % with h ≤ 2.5 cm, 66.1 % at 2 % noise, 23.8 % for a single radius).

## Lesson

Inverting a layer on a substrate with three indenter radii is ill-conditioned: 100 % correct without noise, 78 % at 1 % noise, 46 % at 5 %. A stiff substrate under a soft layer is barely visible. When the new element is "separate the confounder with a second measurement", test conditioning under realistic noise in addition to identifiability without noise. If the simple version without the new element is the one that works, look first for who already has it.

## Prior art

- Oli (Baymatob): "uterine fatigue" sensor during labour; mechanism not read.
- Handheld durometer during caesarean section (NCT06284421).
- Intrauterine device from Pittsburgh.
- External tocodynamometer (relative hardness during contractions, single sensor).
- Electrohysterography and elastography, in research.
- Gao (1992), weak-contrast layered punch solution, used here for verification.

## Reproduce

```
pip install numpy scipy
cd src
python puerta2.py            # gate run, writes ../outputs/puerta2_resumen.txt
python control_sin_ruido.py  # no-noise and 1 % noise control
python verifica.py           # model checks against known limits
```

`puerta2.py` reads the stiffness table `outputs/tabla_g.npz` (5 kB, included). With the table present the gate run takes about 8 seconds. If the table is deleted, the script rebuilds it first, which takes about 10 to 15 minutes. `control_sin_ruido.py` imports `puerta2.py`, so it also reruns the gate. `control_sin_ruido.py` and `verifica.py` take about 1.5 minutes each. Fixed seeds; output labels are in Spanish ("ABANDONAR" means abandon).
