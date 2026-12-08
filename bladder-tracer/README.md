# Bladder volume during continuous irrigation from a tracer residence curve

Measure the absolute fluid volume in the bladder during continuous bladder irrigation after transurethral resection: inject a small bolus of hypertonic saline into the inflow line, read it with a conductivity cell on the outflow, and fit the curve shape to get the volume and the fraction of inflow that short-circuits to the drainage eyes.

## The problem

During continuous irrigation the retained volume is tracked by an inflow/outflow weight balance, whose error accumulates over time. Clots and drainage obstruction are the clinical risk. Real irrigation flow is low: mean 9.5 ± 8.7 mL/min. A one-line estimate: with 200 mL in the bladder at 10 mL/min the mean residence time is 20 min, and short-circuiting lengthens the tail. At that flow a weight balance with 2 % error drifts only about 12 mL/h, so an absolute measurement would only pay off over a whole day.

## Kill criterion

Written before any calculation.

Model: outflow is the sum of a short-circuit fraction b (with the line delay) and a train of n stirred tanks with volume V. Conductivity is proportional to concentration, baseline 9 g/L NaCl, bolus excess 0.1 to 0.5 g. White noise of 0.05 % per 1 s sample, plus a random-walk baseline drift with σ of 0.3 to 1.5 % over 30 min (haematuria, compensated temperature).

Scenarios: V 50 to 400 mL; Q 3 to 60 mL/min (log-uniform); b 0 to 0.9; n 1 to 2; line delay 10 to 60 s, known to ±20 %.

Estimator: least-squares fit of the model plus a linear baseline over an acquisition window, bolus mass known, V_est = (1 − b)·Q·n·τ.

Decision over 2,000 scenarios:

- continue if |V_est − V| ≤ max(25 %, 30 mL) in at least 80 % of scenarios with a 30 min window;
- reorient if this is reached only with a 60 min window, or only with b ≤ 0.5;
- abandon otherwise.

Informative: drift of the weight balance over 24 h (error of 1 to 3 % of throughput) against the curve error.

## What was done

`src/puerta2.py` simulates each scenario, adds noise and drift, and fits amplitude, b, mean time, delay and a linear baseline with `scipy.optimize.least_squares`, for n = 1 and n = 2 and three starting values, keeping the lowest residual. The noisy run used 500 scenarios instead of the 2,000 written in the gate, because of computing time (95 % CI about ±4.5 points).

A noise-free check with 40 cases gave a median error of 0 mL, 92.5 % within the criterion at 30 min and 97.5 % at 60 min. The failures are very low flow with high short-circuit, where the tail lasts hours and looks like baseline drift inside the window.

## Result

Noisy run, 500 scenarios:

| | 30 min window | 60 min window |
|---|---|---|
| Within max(25 %, 30 mL) (required ≥ 80 %) | 51.0 % | 55.8 % |
| With short-circuit b ≤ 0.5 | 77.5 % | 81.1 % |
| With Q < 10 mL/min (typical practice) | 37.8 % | 47.4 % |
| With Q ≥ 10 mL/min | 60.5 % | 61.9 % |
| Median error | 47 mL | 36 mL |

Weight balance at 2 % drifts a median of 365 mL in 24 h (P10 to P90: 116 to 1220 mL).

## Verdict

Died at gate 2: 51.0 % of scenarios within max(25 %, 30 mL) with a 30 min window against the 80 % required. The reorient branch (b ≤ 0.5 at 30 min) reached 77.5 %, just short, and the short-circuit fraction is not known in advance. Over hours the weight balance is better and detects obstruction within minutes.

## Lesson

The flow ranges assumed when the idea was proposed (30 to 150 mL/min) were far from real practice (9.5 ± 8.7 mL/min), a figure that takes a minute to look up. Check real operating parameters before modelling. At low flow the comparator (weight balance) improves exactly where the invention gets worse, so it pays to see how the comparator moves with the same parameter.

## Prior art

- VisIMon (weight balance plus colour); US6183437 (shut-off on drainage obstruction); US2013/0060211; US2018/0360365; batch dilution in peritoneal dialysis (US7507219).
- US4261360: dilution of irrigant by blood and urine measured with conductivity, in resectoscopy.
- US12616947: electrolyte tracer to monitor dilution.
- Gill 2008: conductance measurement of bladder volume in pig bladders.

No direct prior art for tracer-curve volume measurement during irrigation was found in two quick searches.

## Reproduce

```
pip install numpy scipy
python src/puerta2.py 500 1    # noisy run used for the verdict
python src/puerta2.py 40 0     # noise-free check, prints only
```

Arguments are N (default 2000) and noise on/off (default 1). The noisy run with N = 500 takes about 30 to 60 minutes and writes `outputs/puerta2_resumen.txt` (Spanish labels; "ABANDONAR" means abandon). The noise-free check with 40 cases takes about 3 to 4 minutes; its "SEGUIR" line only says the estimator recovers the volume without noise. Fixed seed.
