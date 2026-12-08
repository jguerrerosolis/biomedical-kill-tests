"""Control: without noise the multi-radius estimator should be right almost always (check of errors x 0)."""
import sys
sys.argv = ["x"]
import gate2 as p
for sig in (0.0, 0.01):
    h, E1, E2, ok3, ok1, e3 = p.run(400, sig, 1, 4, 21)
    print(f"noise {sig*100:.0f} %: multi-radius {ok3.mean()*100:.1f} % | median error {abs(e3/E2-1).__array__().mean()*100:.1f} % (mean) | single radius {ok1.mean()*100:.1f} %")
