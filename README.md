# Simulación del parqueadero

Simula los 3 cajeros de pago de un parqueadero: calcula tiempos de espera y servicio, y deja los resultados en un Excel y unas gráficas.

## Instalar

Necesitas Python 3.10 o más reciente. Desde la carpeta del proyecto:

```bash
pip install numpy pandas matplotlib scipy openpyxl
```

Si `pip` no te funciona, prueba con `python -m pip install ...` igual.

## Correr

Desde Visual Studio Code: abre `simulacion_parqueadero.py` y dale a **Run Python File**.

Desde la terminal, parado en la carpeta del proyecto:

```bash
python simulacion_parqueadero.py
```

Se demora un par de minutos haciendo las réplicas, es normal.

## Resultados

- `resultados_simulacion_parqueadero.xlsx`: resumen general, resultados por cajero, promedio por tipo de usuario, y el detalle de una réplica.
- Carpeta `graficas/`: 5 imágenes — réplicas necesarias, tiempos por cajero, usuarios por tipo, verificación/validación, y estado transitorio.

## Si algo falla

- Error de librería (algo como `No module named numpy`): vuelve a correr el `pip install` de arriba.
- No encuentra el archivo: revisa que la terminal esté dentro de la carpeta `simulacion_final`.
- Se demora mucho: normal, está corriendo varias jornadas completas antes de mostrar resultados.