# Simulaciones de sesgo en coherencia de ruido ambiente

`sesgos_cpu.py` mide el sesgo y la cobertura de la velocidad de fase estimada con pares de sensores y ruido ambiente, cuando las fuentes de ruido no rodean al arreglo. Los casos son simulados; `datos_sesgo.npz` aporta la forma de las incertidumbres de 17 capturas ya procesadas.

Las simulaciones corren en GitHub Actions al cambiar `LANZAR.txt`, y cada tarea deja un CSV como artefacto.
