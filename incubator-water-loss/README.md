# Preterm evaporative water loss from the incubator vapour balance

Measure the evaporative water loss (skin and breath) of an extremely preterm infant continuously and without contact, from the water vapour balance the incubator already controls: water added by the humidifier plus water evaporated by the infant equals water carried out by the renewed air (plus any condensation).

## The problem

Insensible water loss in preterm infants is estimated today from weight differences and daily fluid balances. Evaporimetry exists but is a research method.
The difficulty is visible in a hand calculation: at 85 % RH a 700 g infant evaporates about 1 to 1.5 g/h, while the humidifier replaces about 40 g/h (about 1 L/day in a common commercial incubator). The ventilation term has to be known to within 1 to 3 %.

## Kill criterion

Written before any calculation.

Model: E_est = Q_est·(c_in,est − c_room,est) − H_measured, with the incubator calibrated empty (fixed biases cancel) and residual errors during use (1σ, log-uniform between the limits):

- drift of air renewal Q after calibration: 2 to 5 %;
- inside humidity: 1 to 2 % RH;
- room humidity (added sensor): 1 to 2 % RH; room temperature: 0.3 °C;
- measured water replaced (weighing or heater power, 6 h window): 1 to 3 %.

Scenarios: Q 15 to 40 L/min; inside air 34 to 37 °C at 50 to 90 % RH; room 22 to 26 °C at 30 to 60 % RH; weight 0.5 to 1.5 kg; transepidermal loss at 50 % RH of 10 to 60 g/m²·h, scaling with (1 − RH)/0.5; body surface 0.06 to 0.12 m² (proportional to weight^0.5); respiratory loss 0.1 to 0.3 g/h. No condensation (favourable case; condensation can only make it worse).

Decision over 100,000 scenarios:

- continue if |E_est − E| ≤ 20 mL/kg/day in at least 80 % of scenarios;
- reorient if this is reached only with ±40 mL/kg/day, or only at RH ≤ 60 %;
- abandon otherwise.

## What was done

Monte Carlo of the vapour balance (`src/puerta2.py`), absolute humidity from the Magnus formula, 100,000 scenarios drawn from the ranges above. As an informative check, the same run with all sensor errors scaled by 0.5, 0.25, 0.1 and 0.05.

## Result

| Quantity | Value |
|---|---|
| Infant evaporation | median 1.89 g/h (P10 to P90: 0.85 to 3.92) |
| Water carried out by renewed air | median 29.0 g/h; infant signal is 6.5 % of it |
| Median estimator error | 1.02 g/h, i.e. 25 mL/kg/day |
| Within ±20 mL/kg/day (required ≥ 80 %) | 41.2 % |
| Within ±40 mL/kg/day | 68.4 % |
| Within ±20 mL/kg/day at RH ≤ 60 % | 47.1 % |

With sensor errors × 0.25 the fraction within ±20 mL/kg/day rises to 91.0 %. That means air renewal stable to 0.5 to 1.25 %, humidity to ±0.25 to 0.5 % RH and replaced water to ±0.25 to 0.75 %. The best capacitive humidity sensors give about ±1 % RH and drift at high humidity.

## Verdict

Died at gate 2: 41.2 % of scenarios within ±20 mL/kg/day against the 80 % required (68.4 % within ±40), so neither the continue nor the reorient branch was met.

## Lesson

Before writing code, do the one-line calculation of signal against the large term that has to be subtracted, times the sensor error. A balance in which the signal is under 10 % of what is subtracted needs sensors at about 1 %. Raising humidity does not help, because it increases the ventilation term and lowers the infant's evaporation at the same time. A sign error in the estimator was caught because better sensors gave worse accuracy; a sweep of sensor errors towards zero is a cheap test that the estimator returns to the truth.

## Prior art

- Incubator humidity control: US7442163, US5336156, US11786690. None estimates the infant's loss in the excerpts read; claims were not read.
- Evaporimetry (Sedin), used in research.

## Reproduce

```
pip install numpy
python src/puerta2.py
```

Python 3 with NumPy. Runs in about 1 second. Writes `outputs/puerta2_resumen.txt` (Spanish labels; "Decisión literal: ABANDONAR" means the literal decision is abandon). Fixed seed, so the output matches the reference file exactly.
