"""Control: sin ruido el estimador con varios radios debe acertar casi siempre (comprobación de errores x 0)."""
import sys
sys.argv = ["x"]
import puerta2 as p
for sig in (0.0, 0.01):
    h, E1, E2, ok3, ok1, e3 = p.corre(400, sig, 1, 4, 21)
    print(f"ruido {sig*100:.0f} %: varios radios {ok3.mean()*100:.1f} % | error mediano {abs(e3/E2-1).__array__().mean()*100:.1f} % (media) | un radio {ok1.mean()*100:.1f} %")
