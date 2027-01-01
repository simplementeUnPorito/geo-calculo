#!/bin/bash
# correr.sh CAMPO DESDE HASTA NUCLEOS: reparte simulaciones de sesgos_cal.py y escribe los resultados por pantalla (líneas DATO)
cd /tmp; git clone -q --depth 1 https://github.com/simplementeUnPorito/geo-calculo; cd geo-calculo; pip install -q numpy scipy numba 2>/dev/null; export DATOS=datos_momentos.npz NUMBA_NUM_THREADS=1; python sesgos_cal.py una 999 1000 20 0 2; rm -f cal_*; echo LISTO
for a in $(seq $2 $(($3-1))); do for l in 0 0.5; do echo "$1 $a $((a+1)) 400 $l 2"; done; done > tareas
cat > uno.sh <<'F'
d=$(mktemp -d); cp *.py *.npz $d; cd $d; python sesgos_cal.py $@ >/dev/null 2>$d/e || echo "FALLO $@ $(tail -1 $d/e)"; for x in cal_*.csv; do tail -n +2 $x | sed "s/^/DATO,$1,$5,/"; done; rm -rf $d
F
xargs -a tareas -P $4 -L 1 bash uno.sh; echo TERMINE
