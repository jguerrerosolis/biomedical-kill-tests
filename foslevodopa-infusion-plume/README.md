# Levodopa precipitation around a subcutaneous foslevodopa infusion

Test whether tissue phosphatases convert enough foslevodopa near the cannula tip for free levodopa to exceed its solubility and precipitate, which would explain the infusion-site nodules.

## The problem

Continuous subcutaneous infusion of foslevodopa-foscarbidopa (Vyalev, Produodopa) causes infusion-site reactions in almost all patients: nodules of 1 to 4 cm in the first days, aseptic cellulitis, panniculitis. They are the main cause of discontinuation. Published biopsy reports attribute them to reactive inflammation from the high drug concentration and propose no specific mechanism.

The solution has a pH of about 7.4, an osmolality of 2200 to 2700 mOsm/kg and 240 mg/mL of foslevodopa (about 171 mg/mL levodopa equivalent). Levodopa dissolves to about 5.8 mg/mL in water, and one patent reports precipitation above about 10 mg/mL even in supersaturated solution. The hypothesis was that conversion near the tip releases levodopa faster than it is absorbed. It would fit two observations: nodules depend on infused volume, and biopsies show neutrophil infiltrates, as in crystal reactions.

## Kill criterion

Each gate is in the docstring of its script, fixed before running.

- Test 1 (`penacho.py`): fraction of 2000 scenarios in which levodopa exceeds 10 mg/mL anywhere. Below 10 %, dies; above 50 %, continues; in between, inconclusive.
- Test 2 (`penacho_pk.py`): for each of two readings of the fraction converted locally, the fraction of scenarios with interstitial levodopa above 5.8 mg/mL. Below 10 %, precipitation is improbable under that reading; above 50 %, plausible.
- Test 3 (`penacho_mm.py`, saturable conversion): fraction of scenarios with interstitial levodopa above 5.8 mg/mL. Below 10 %, dies; above 50 %, continues; otherwise inconclusive.

## What was done

All three tests use a steady-state spherical model around the cannula tip (r0 = 0.3 mm): radial convection from the infusion with water reabsorption, diffusion, conversion of prodrug to levodopa, and absorption of both. Common ranges: flow 0.15 to 0.7 mL/h, interstitial porosity 0.2 to 0.4, effective diffusivity 1 to 4·10⁻¹⁰ m²/s, immediate osmotic dilution at the outlet 1 to 8 times.

- Test 1: first-order conversion with a characteristic time of 1 min to 6 h, absorption time 0.25 to 2 h.
- Test 2: absorption time 0.1 to 0.5 h, from the prodrug reaching plasma with a Tmax of 0.25 h after subcutaneous dosing in rat and dog. Reading A sets the local converted fraction at 0 to 0.3, reading B at 0.7 to 0.95. Plasma data do not decide between them.
- Test 3: Michaelis-Menten conversion. A manufacturer patent reports slow dephosphorylation in human skin homogenate (t½ 592 min at 3 mg/mL), fast in human blood (t½ 31 min) and none in liver or kidney S9; the table values were read from a summary and not checked literally. Tissue t½ was set at 3 to 60 min (10 to 200 times the homogenate enzyme), Km at 0.3 to 30 mM, absorption at 0.1 to 0.5 h. At the cannula the prodrug is at about 870 mM, far above any of these Km values. 1500 scenarios.

## Result

| Test | Key numbers |
|---|---|
| 1, first order | 0.61 of scenarios above 10 mg/mL (continues); peak levodopa median 14.8 mg/mL (p5 1.4, p95 69.8) |
| 2, reading A | 0.11 above 5.8 mg/mL, median peak 2.0 mg/mL |
| 2, reading B | 1.00 above 5.8 mg/mL, median peak 22.3 mg/mL |
| 3, Michaelis-Menten | 0.011 above 5.8 mg/mL, 0.001 above 10; median peak 0.27 mg/mL (p95 2.84) |
| 3, Km 10 to 30 mM only | 0.05 above 5.8 mg/mL |

Test 1 depended entirely on the unknown local conversion time: the fraction above 10 mg/mL fell from 0.99 for 1 to 10 min to 0.04 for 2 to 6 h (breakdown in `outputs/salida_penacho.txt`).

## Verdict

Dies at test 3: with saturable conversion, 1.1 % of 1500 scenarios exceed 5.8 mg/mL against a kill threshold of 10 %, and the median peak interstitial levodopa is 0.27 mg/mL.

## Lesson

At 870 mM substrate the phosphatase runs at its maximum rate, and first-order half-lives measured at µg/mL greatly overestimate local production. In a model of enzymatic conversion of a concentrated dose, use Michaelis-Menten kinetics from the start; a first-order model passed what the saturable kinetics failed. The first premise (an alkaline plume) was also false, since the solution has a pH of 7.4: check the product data sheet before modelling.

## Prior art

- Biopsy reports: Yoshihara 2025, Weise and Haferkamp 2025, Blaise 2025. None mentions crystals or precipitate.
- FDA pharmacology review (dogs, 28 days and 13 weeks): mononuclear infiltrates, fibrosis, abscesses attributed to infection.
- US20140088192A1 (Synagile, abandoned): nodules with levodopa ester prodrugs in minipigs and volunteers.
- US10174061B2 (AbbVie), example 15: in vitro dephosphorylation by tissue.
- Savaryn 2024: plasma foslevodopa about 86 to 92 ng/mL and levodopa about 690 ng/mL during subcutaneous infusion in healthy volunteers.

## Reproduce

Requires Python 3 with NumPy and SciPy (tested with Python 3.15, NumPy 2.5.5, SciPy 1.18.1). Run from this folder:

```
python src/penacho.py       # test 1, about 2 min, writes outputs/resultados_penacho.csv (about 300 kB, not committed)
python src/penacho_pk.py    # test 2, about 2 min
python src/penacho_mm.py    # test 3, about 2 min, writes outputs/resultados_penacho_mm.csv
```

The breakdown by conversion time at the end of `outputs/salida_penacho.txt` was computed afterwards from the test 1 CSV:

```
python -c "import numpy as np; F=np.loadtxt('outputs/resultados_penacho.csv',delimiter=','); print('global >5.8:', round(np.mean(F[:,4]>5.8),2)); [print(a,b,'>10:',round(np.mean(F[(F[:,1]>=a)&(F[:,1]<b),4]>10),2),' >5.8:',round(np.mean(F[(F[:,1]>=a)&(F[:,1]<b),4]>5.8),2)) for a,b in [(1,10),(10,30),(30,60),(60,120),(120,360)]]"
```

Reference outputs are in `outputs/`. Printed text is in Spanish.
