# Correcting thermodilution cardiac output for tricuspid regurgitation

Fit a two-chamber model with regurgitant backflow to the whole thermodilution curve and report a cardiac output corrected for tricuspid regurgitation (TR).

## The problem

Patients with pulmonary hypertension and TR need a reliable measurement of cardiac output, usually obtained by pulmonary artery thermodilution. A 2025 study in pulmonary hypertension found that the discrepancy with Fick increases by 19 % with moderate or severe TR and that 11.8 % of patients change haemodynamic classification ([Pulm Circ 2025](https://doaj.org/article/7d1027770c9644888a02edab19a88604)). In dogs the bias changes sign with flow, with underestimation above about 2.3 L/min and overestimation below about 1 L/min (Heerdt 2001). Clinical studies are small and contradictory ([JIC 2023](https://hmpgloballearningnetwork.com/site/jic/original-contribution/thermodilution-assessment-cardiac-index-patients-tricuspid)). No model explaining the mechanism or correction was found.

## Kill criterion

Written in the docstring of `src/modelo.py` before computing.

- P1 (mechanism, informative only): does the model reproduce the change in sign of the bias with flow reported by Heerdt?
- P2 (the gate), in moderate or severe TR (r ≥ 0.3): continue if the corrected estimate is within ±10 % in at least 80 % of cases and improves on the monitor by at least 15 percentage points. Dies if the corrected estimate does not improve on the monitor by at least 5 points or falls below 60 %. Otherwise the script reports inconclusive.
- P3 (informative): is the regurgitant fraction r estimated with error ≤ 0.1 in at least 70 % of cases, separately from a dilated right ventricle?

## What was done

- Cold bolus into the right atrium (40 to 120 mL), which empties into the right ventricle (100 to 300 mL; the dilated ventricle is the confounder). TR returns a flow Q·r/(1 − r) from ventricle to atrium, with r from 0 to 0.6. First-order heat loss of 0 to 0.01 1/s in both chambers. Pulmonary artery: 1 s delay and a thermistor with a 1 s time constant. Cardiac output 1 to 7 L/min.
- Noise: respiratory temperature oscillation of 0.01 to 0.03 °C at 0.2 to 0.3 Hz plus 0.005 °C white noise.
- Monitor: Stewart-Hamilton integration to 30 % of the peak with exponential extrapolation fitted between 70 % and 30 % of the downslope.
- Corrected estimate: least-squares fit of the two-chamber TR model (Q, atrial volume, ventricular volume, r) to the whole 40 s curve, with heat loss fixed at the population mean (0.005 1/s).
- 150 simulated cases, 100 with r from 0.3 to 0.6 and 50 with r below 0.3.

## Result

| Quantity | Value |
|---|---|
| P1, monitor bias without noise, r = 0, from 0.8 to 6 L/min | +8 % to −1 % |
| P1, same with r = 0.4 | +9 % to −1 % |
| P2, r ≥ 0.3: monitor within ±10 % | 88 % |
| P2, r ≥ 0.3: corrected within ±10 % | 100 % |
| P2, improvement | 12 points (15 required to continue, 5 to avoid dying) |
| P3, r estimated within 0.1 | 53 % of cases |

## Verdict

The literal gate result is inconclusive: the corrected fit is within ±10 % in 100 % of moderate or severe TR cases against 88 % for the monitor, a gain of 12 points where 15 were required. The idea was discarded because P1 failed: with r = 0.4 the monitor bias (+9 % to −1 %) is almost the same as without TR (+8 % to −1 %), so the model does not contain the clinical error the correction was meant to fix.

## Lesson

The mean transit time equals V/Q even with internal recirculation, because all the indicator eventually passes the thermistor, so backflow between atrium and ventricle does not bias the area under the curve. The clinical error must come from somewhere else, for example backflow into the venae cavae and hepatic veins with loss of cold, incomplete mixing, or error in the Fick reference, and testing that needs raw patient curves, which are not openly available. The small gain of the fit comes from integrating the tail better, an established technique (whole-curve and gamma-variate fitting). Before designing a correction, check that a minimal model reproduces the error you want to correct.

## Prior art

- Heerdt 2001, flow dependency of the error in thermodilution cardiac output, in dogs (doi 10.1053/jcan.2001.21947).
- Pulm Circ 2025 and JIC 2023, linked above.
- General curve extrapolation against recirculation ([JECT 1987](https://ject.edpsciences.org/articles/ject/pdf/1987/02/ject1987192p221.pdf)).

## Reproduce

Requires Python 3 with NumPy and SciPy (tested with Python 3.15, NumPy 2.5.5, SciPy 1.18.1). Run from this folder:

```
python src/modelo.py
```

It took under 2 minutes on a desktop PC (about 105 s with other scripts running in parallel) and prints progress every 25 cases. The reference output is `outputs/salida.txt`. Printed text is in Spanish.
