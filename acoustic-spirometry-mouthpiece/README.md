# Dual-frequency acoustic mouthpiece to check lip seal and glottis in home spirometry

A spirometer mouthpiece with a speaker and a MEMS microphone in its wall that measures the acoustic input impedance at 120 and 650 Hz during the pause before the blow, and blocks the manoeuvre if there is a perioral leak or a closed glottis.

## The problem

In unsupervised home spirometry, a leak around the lips or a closed glottis spoils the manoeuvre. The idea, as proposed, claimed that a leak would change |Z_in| at 120 Hz by more than 15 dB and that a closed glottis would show a phase of −90°, and took 1 to 3e5 Pa·s/m³ as the open-airway load at 120 Hz. The flowmeter cannot be closed off to help the measurement: ATS/ERS limits back-pressure to 1.5 cmH₂O/(L/s), about 1.5e5 Pa·s/m³.

## Kill criterion

Written before any calculation.

Question: with the stated geometry (10 cm tube, 25 mm bore) and realistic physiological airway variability, does a deterministic classifier using Z_in at 120 and 650 Hz separate "valid" from "leak" and from "closed glottis"?

Model: 1D transmission line with viscothermal losses (Keefe) for tube, oral cavity, pharynx, glottis, trachea and a lung load. Leak as a slit (exact viscous slit formula) in parallel at the lip node. Cheek wall as mass, spring and damper in parallel. Source and microphone at the tube midpoint; Z_in is the driving-point impedance.

Variability (uniform): flowmeter resistance 0 to 1.5e5; oral cavity 5 to 8 cm and 1.5 to 5 cm²; pharynx 5 to 8 cm and 2 to 4.5 cm²; open glottis 0.5 to 2 cm²; trachea 9 to 13 cm and 1.8 to 3.2 cm²; lung load 0.3 to 1.5 times the tracheal characteristic impedance; cheek compliance 0.3 to 1.5 mL/kPa with resonance 60 to 200 Hz; source gain error 1 dB (σ).

Classes: valid (lips sealed, glottis open); leaks of 2, 5, 10 and 20 mm² with glottis open; closed glottis sealed; closed glottis with leak. N = 3000 per class. Features: phase and magnitude (dB) of Z_in at 120 and 650 Hz, plus the frequency of the first |Z_in| peak between 400 and 1800 Hz. Classifier: cross-validated LDA (an upper bound for any simple deterministic classifier on these features).

- C1: check the stated figures. If the open airway is not purely resistive at 120 Hz, the premise "valid = resistance with no pole shift" falls.
- C2: valid against 10 mm² leak (glottis open): sensitivity ≥ 90 % at specificity ≥ 90 %. Otherwise abandon.
- C3: valid against sealed closed glottis: same threshold.
- C4: valid against all reject classes together: same threshold.
- Passes if C2 and C3 hold.

## What was done

`src/modelo.py` runs C1 and the Monte Carlo (7 classes × 3000 draws). `src/variantes.py` is an unplanned exploratory run that moves the source and changes the flowmeter resistance (1000 draws per class).

## Result

- C1: the two 300 Hz reactances match the statement (−1.50e6 and +2.26e6). The open airway at 120 Hz is about 1.5e6 (Re 1.49e6, Im +2.20e5), close to the tracheal characteristic impedance (1.6e6), the same order as the leak. The 1 to 3e5 figure is low-frequency airway resistance (oscillometry, ≤ 10 Hz). A 10 mm² slit at 300 Hz is 9.5e5 + j2.7e6.
- C2, 10 mm² leak: AUC 0.68, sensitivity 28 % at 90 % specificity. 20 mm²: 45 %. 5 and 2 mm²: chance level.
- C3, closed glottis: AUC 0.99, sensitivity 98 %. Passes.
- C4, all rejects: AUC 0.76, sensitivity 49 %.
- Median |Z_in| at 120 Hz changes by −0.7 dB with a 10 mm² leak; phase at 120 Hz is about +47° in every class, closed glottis included.

Exploratory variants, sensitivity at 90 % specificity for a 10 mm² leak: 26 % (source at midpoint), 43 % (source near the mouth, flowmeter within the standard), 68 % and 71 % (nearly closed far end, 1 to 3e6, outside the standard).

## Verdict

Died at gate 2 (C2): sensitivity 28 % at 90 % specificity for a 10 mm² leak against 90 % required. No source position with a flowmeter within the ATS/ERS back-pressure limit reached 90 %.

## Lesson

The tube, open through the flowmeter, short-circuits the source: about 1.8e5 at 120 Hz against ≥ 1e6 for the mouth load, so Z_in hardly depends on what lies behind the lips. A wall probe on an open tube only sees the load behind it if that load is comparable to or smaller than the tube's own impedance towards the open end; compare the two before promising decibels. Also check that the measurement happens when the failure happens: here the probe measures in the pause, while leaks and glottic closure that spoil the manoeuvre occur during the blow, when flow noise covers the probe.

## Prior art

Cited in the original idea and not checked further, because the physics failed first: WO2013170131A1, WO2017165761A1 (detects glottic closure from the flow-time curve), US10869638B2.

## Reproduce

```
pip install numpy
cd src
python modelo.py > ../outputs/corrida1.txt
python variantes.py > ../outputs/corrida2_variantes.txt
```

Impedances are in Pa·s/m³. `modelo.py` takes about 2 minutes and `variantes.py` about 1.5 minutes. Fixed seed (1); outputs match the reference files exactly. Labels in the output are in Spanish ("valido" = valid, "fuga" = leak, "cerrada" = closed glottis).
