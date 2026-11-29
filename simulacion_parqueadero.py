# Simulacion de eventos discretos - cajeros de pago de parqueadero (Supercentro)
# 3 cajeros independientes (M/M/1 c/u), sin cambio de fila ni desercion.
# Cada cliente se asigna al cajero con menor "tiempo libre" (fila mas corta).
#
# Supuestos (el enunciado no los fija):
# 1. El 55% restante de usuarios se divide en partes iguales: 27.5% Lento, 27.5% Muy lento.
# 2. Jornada de 12 horas / 720 min (el enunciado no da la duracion de este punto de pago).
# 3. Las probabilidades por tipo y las medias de llegada por tipo no son compatibles entre
#    si como procesos Poisson independientes superpuestos. Se usa una sola llegada general
#    (media ponderada por probabilidad) y el tipo se sortea aparte con esas probabilidades.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graficas")
os.makedirs(OUT_DIR, exist_ok=True)


def guardar_fig(nombre, dpi=150, intentos=10):
    """Guarda la figura actual. En Windows el PNG puede estar bloqueado por
    otro programa (visor de Fotos, OneDrive/TeraBox sincronizando), lo que
    produce OSError [Errno 22]/[Errno 13]. Reintenta y, si sigue bloqueado,
    guarda con un nombre alternativo para no detener la simulacion."""
    import io, time
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi)
    ruta = os.path.join(OUT_DIR, nombre)
    for _ in range(intentos):
        try:
            with open(ruta, "wb") as f:
                f.write(buf.getvalue())
            return ruta
        except OSError:
            time.sleep(0.5)
    base, ext = os.path.splitext(ruta)
    alt = f"{base}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
    with open(alt, "wb") as f:
        f.write(buf.getvalue())
    print(f"AVISO: '{nombre}' esta bloqueado por otro programa; guardado como {os.path.basename(alt)}")
    return alt

TIPOS = ["Rapido", "Normal", "Lento", "Muy lento"]
MEDIA_SERVICIO = {"Rapido": 1, "Normal": 3, "Lento": 4, "Muy lento": 6}   # min
MEDIA_LLEGADA = {"Rapido": 3, "Normal": 3, "Lento": 5, "Muy lento": 7}    # min, por tipo
PROB_TIPO = {"Rapido": 0.25, "Normal": 0.20, "Lento": 0.275, "Muy lento": 0.275}

N_CAJEROS = 3
JORNADA_MIN = 720
MEDIA_LLEGADA_GENERAL = sum(PROB_TIPO[t] * MEDIA_LLEGADA[t] for t in TIPOS)
SEMILLA_BASE = 1000


def simular_jornada(seed, jornada_min=JORNADA_MIN, n_cajeros=N_CAJEROS):
    """Una jornada completa -> DataFrame con un registro por cliente atendido."""
    rng = np.random.default_rng(seed)
    probs = [PROB_TIPO[t] for t in TIPOS]

    registros = []
    t = 0.0
    libre_desde = [0.0] * n_cajeros

    while True:
        t += rng.exponential(MEDIA_LLEGADA_GENERAL)
        if t > jornada_min:
            break
        tipo = rng.choice(TIPOS, p=probs)
        cajero = int(np.argmin(libre_desde))
        inicio = max(t, libre_desde[cajero])
        espera = inicio - t
        servicio = rng.exponential(MEDIA_SERVICIO[tipo])
        salida = inicio + servicio
        libre_desde[cajero] = salida
        registros.append({
            "llegada": t, "tipo": tipo, "cajero": cajero,
            "espera_cola": espera, "tiempo_servicio": servicio,
            "salida": salida, "tiempo_sistema": espera + servicio,
        })

    return pd.DataFrame(registros)


def determinar_num_replicas(r_max=60, precision_relativa=0.05, confianza=0.95):
    """Numero de replicas por precision relativa (Law & Kelton): la primera
    n cuyo semiancho del IC 95%, como proporcion del promedio, baja del 5%."""
    kpis = np.array([simular_jornada(seed=SEMILLA_BASE + r)["tiempo_sistema"].mean()
                      for r in range(r_max)])

    prom_acum = np.zeros(r_max)
    semiancho = np.full(r_max, np.nan)
    n_replicas = r_max
    for n in range(1, r_max + 1):
        muestra = kpis[:n]
        m = muestra.mean()
        prom_acum[n - 1] = m
        if n >= 2:
            s = muestra.std(ddof=1)
            tval = stats.t.ppf(1 - (1 - confianza) / 2, n - 1)
            hw = tval * s / np.sqrt(n)
            semiancho[n - 1] = hw
            if n_replicas == r_max and (hw / m) < precision_relativa:
                n_replicas = n

    x = np.arange(1, r_max + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(x, prom_acum, marker="o", ms=3, color="#2D6CDF", label="Promedio acumulado")
    plt.fill_between(x, prom_acum - semiancho, prom_acum + semiancho,
                      color="#2D6CDF", alpha=0.15, label=f"IC {int(confianza*100)}%")
    plt.axvline(n_replicas, color="#E2725B", linestyle="--", label=f"Replicas elegidas: {n_replicas}")
    plt.xlabel("Numero de replicas acumuladas")
    plt.ylabel("Promedio acumulado del tiempo en el sistema (min)")
    plt.title("Determinacion del numero de replicas (precision relativa del promedio)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    guardar_fig("g1_convergencia_replicas.png")
    plt.close()

    return n_replicas, prom_acum


def analisis_principal(n_replicas):
    corridas = [simular_jornada(seed=SEMILLA_BASE + r) for r in range(n_replicas)]

    # Punto 1: tiempo promedio de atencion por cajero
    filas = []
    for i in range(N_CAJEROS):
        serv, esp, sist, atendidos, ocupacion = [], [], [], [], []
        for df in corridas:
            sub = df[df.cajero == i]
            serv.append(sub["tiempo_servicio"].mean())
            esp.append(sub["espera_cola"].mean())
            sist.append(sub["tiempo_sistema"].mean())
            atendidos.append(len(sub))
            ocupacion.append(sub["tiempo_servicio"].sum() / JORNADA_MIN)
        filas.append({
            "Cajero": i,
            "T. servicio (min)": round(np.mean(serv), 3),
            "T. espera (min)": round(np.mean(esp), 3),
            "T. sistema (min)": round(np.mean(sist), 3),
            "Utilizacion": round(np.mean(ocupacion), 3),
            "Atendidos/dia": round(np.mean(atendidos), 1),
        })
    cajero_df = pd.DataFrame(filas)

    plt.figure(figsize=(7, 5))
    plt.bar(cajero_df["Cajero"].astype(str), cajero_df["T. servicio (min)"],
            color=["#2D9D8A", "#E4C06B", "#E2725B"])
    for x, y in zip(cajero_df["Cajero"].astype(str), cajero_df["T. servicio (min)"]):
        plt.text(x, y + 0.03, f"{y:.2f}", ha="center")
    plt.xlabel("Cajero"); plt.ylabel("Tiempo de servicio (min)")
    plt.title("Punto 1 - Tiempo promedio de atencion por cajero")
    plt.tight_layout()
    guardar_fig("g2_cajero_tiempos.png")
    plt.close()

    # Punto 2: promedio de usuarios de cada tipo (todos los cajeros)
    conteos = [df.groupby("tipo").size() for df in corridas]
    tipo_df = pd.concat(conteos, axis=1).reindex(TIPOS).fillna(0)
    tipo_resultado = tipo_df.mean(axis=1).round(1).reset_index()
    tipo_resultado.columns = ["Tipo usuario", "Promedio/dia"]

    plt.figure(figsize=(8, 5))
    plt.bar(tipo_resultado["Tipo usuario"], tipo_resultado["Promedio/dia"],
            color=["#2D9D8A", "#E4C06B", "#E2725B", "#8E6FB5"])
    plt.ylabel("Promedio de usuarios por dia")
    plt.title("Punto 2 - Promedio de usuarios por tipo (todos los cajeros)")
    plt.tight_layout()
    guardar_fig("g3_usuarios_tipo.png")
    plt.close()

    # Punto 3: indicadores para decidir si los cajeros actuales bastan
    espera_lentos = [df[df.tipo.isin(["Lento", "Muy lento"])]["espera_cola"].mean() for df in corridas]
    utilizacion_prom = float(cajero_df["Utilizacion"].mean())
    espera_general_prom = float(np.mean([df["espera_cola"].mean() for df in corridas]))
    espera_lentos_prom = float(np.mean(espera_lentos))

    return corridas, cajero_df, tipo_resultado, utilizacion_prom, espera_general_prom, espera_lentos_prom


def grafica_vyv():
    etapas = [
        ("Verificacion", "El codigo reproduce\nel modelo logico\n(pruebas unitarias,\ncasos extremos)"),
        ("Calibracion", "Se ajustan parametros\n(medias, N cajeros)\ncontra el enunciado\ny datos esperados"),
        ("Validacion", "Se compara el\ncomportamiento simulado\ncontra el\ncomportamiento esperado\ndel sistema real"),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    box_w, box_h = 2.6, 1.6
    xs = [0.5, 4.2, 7.9]
    colors = ["#2D6CDF", "#2D9D8A", "#E2725B"]
    for (titulo, desc), x, c in zip(etapas, xs, colors):
        ax.add_patch(plt.Rectangle((x, 0.3), box_w, box_h, facecolor=c, alpha=0.15, edgecolor=c, linewidth=2))
        ax.text(x + box_w / 2, 0.3 + box_h - 0.3, titulo, ha="center", va="top",
                fontsize=12, fontweight="bold", color=c)
        ax.text(x + box_w / 2, 0.3 + box_h / 2 - 0.15, desc, ha="center", va="center", fontsize=8.5)
    for x in xs[:-1]:
        ax.annotate("", xy=(x + box_w + 0.5, 1.1), xytext=(x + box_w, 1.1),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#444"))
    ax.set_xlim(0, 11); ax.set_ylim(0, 2.3)
    ax.set_title("Proceso de verificacion, calibracion y validacion del modelo", fontsize=12)
    plt.tight_layout()
    guardar_fig("g4_proceso_vyv.png")
    plt.close()


def analisis_transitorio(n_corridas=30, paso_muestreo=1.0, ventana=15, tolerancia=0.12, ventana_sostenida=60):
    """Welch (1983): promedia L(t) (clientes en el sistema) entre varias
    corridas independientes (todas arrancan en 0) y suaviza con promedio
    movil. El fin del transitorio es el primer tramo sostenido dentro de la
    banda de tolerancia alrededor del valor de estado estable."""
    tiempos = np.arange(0, JORNADA_MIN, paso_muestreo)
    l_t_por_corrida = []
    for r in range(n_corridas):
        df = simular_jornada(seed=SEMILLA_BASE + 900 + r)
        llegada, salida = df["llegada"].values, df["salida"].values
        l_t = np.array([np.sum((llegada <= tt) & (salida > tt)) for tt in tiempos])
        l_t_por_corrida.append(l_t)
    l_t_por_corrida = np.array(l_t_por_corrida)

    l_t_promedio = l_t_por_corrida.mean(axis=0)
    prom_movil = pd.Series(l_t_promedio).rolling(ventana, center=True).mean().values

    valor_final = np.nanmean(prom_movil[len(prom_movil) // 2:])
    banda = tolerancia * valor_final

    # primer tramo sostenido (ventana_sostenida min) dentro de la banda;
    # exigir esto hasta el final del dia es demasiado estricto para una
    # variable con variabilidad natural como L(t)
    corte, encontrado = 0, False
    for idx in range(len(prom_movil)):
        tramo = prom_movil[idx:idx + ventana_sostenida]
        tramo = tramo[~np.isnan(tramo)]
        if len(tramo) < ventana_sostenida * 0.8:
            continue
        if np.all(np.abs(tramo - valor_final) <= banda):
            corte, encontrado = idx, True
            break
    if not encontrado:
        corte = int(np.nanargmin(np.abs(prom_movil - valor_final)))
    corte_min = tiempos[corte]

    promedio_antes = np.nanmean(l_t_promedio)
    promedio_despues = np.nanmean(l_t_promedio[corte:])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    axes[0].plot(tiempos, l_t_promedio, color="#F3B8A8", linewidth=0.9, label="Promedio entre corridas")
    axes[0].plot(tiempos, prom_movil, color="#E2725B", linewidth=2.2, label="Promedio movil (Welch)")
    axes[0].axhline(promedio_antes, color="gray", linestyle=":", label=f"Promedio general: {promedio_antes:.2f}")
    axes[0].axvline(corte_min, color="#2D6CDF", linestyle="--", label=f"Fin transitorio (min {corte_min:.0f})")
    axes[0].set_title("Antes: incluye estado transitorio")
    axes[0].set_xlabel("Tiempo simulado (min)")
    axes[0].set_ylabel("Clientes en el sistema L(t), promedio entre corridas")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    tiempos_despues = tiempos[corte:]
    l_t_despues = l_t_promedio[corte:]
    prom_movil_despues = pd.Series(l_t_despues).rolling(ventana, center=True).mean().values
    axes[1].plot(tiempos_despues, l_t_despues, color="#B9E4DA", linewidth=0.9, label="Promedio entre corridas")
    axes[1].plot(tiempos_despues, prom_movil_despues, color="#2D9D8A", linewidth=2.2, label="Promedio movil (Welch)")
    axes[1].axhline(promedio_despues, color="gray", linestyle=":", label=f"Promedio estado estable: {promedio_despues:.2f}")
    axes[1].set_title("Despues: estado transitorio eliminado")
    axes[1].set_xlabel("Tiempo simulado (min, desde el fin del transitorio)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    plt.suptitle("Punto 5 - Eliminacion del estado transitorio (antes / despues)")
    plt.tight_layout()
    guardar_fig("g5_transitorio_antes_despues.png")
    plt.close()

    return corte_min, promedio_antes, promedio_despues, n_corridas


if __name__ == "__main__":
    print("Media de llegada general (ponderada):", round(MEDIA_LLEGADA_GENERAL, 3), "min")

    n_replicas, prom_acum = determinar_num_replicas()
    print("Numero de replicas determinado:", n_replicas)

    corridas, cajero_df, tipo_resultado, utilizacion_prom, espera_general_prom, espera_lentos_prom = \
        analisis_principal(n_replicas)

    print("\n--- Punto 1: tiempo promedio de atencion por cajero ---")
    print(cajero_df.to_string(index=False))
    cajero_min = cajero_df.loc[cajero_df["T. servicio (min)"].idxmin()]
    cajero_max = cajero_df.loc[cajero_df["T. servicio (min)"].idxmax()]
    print(f"Cajero con MENOR tiempo: {int(cajero_min.Cajero)} ({cajero_min['T. servicio (min)']} min)")
    print(f"Cajero con MAYOR tiempo: {int(cajero_max.Cajero)} ({cajero_max['T. servicio (min)']} min)")

    print("\n--- Punto 2: promedio de usuarios por tipo ---")
    print(tipo_resultado.to_string(index=False))

    print("\n--- Punto 3: indicadores para la decision ---")
    print("Utilizacion promedio por cajero:", round(utilizacion_prom, 3))
    print("Espera promedio general (min):", round(espera_general_prom, 3))
    print("Espera promedio general (seg):", round(espera_general_prom * 60, 3))

    
    print("Espera promedio usuarios Lento/Muy lento (min):", round(espera_lentos_prom, 3))
    print("Espera promedio usuarios Lento/Muy lento (seg):", round(espera_lentos_prom * 60, 3))

    grafica_vyv()

    corte_min, prom_antes, prom_despues, n_corridas_welch = analisis_transitorio()
    print("\n--- Punto 5: estado transitorio ---")
    print(f"Corridas independientes usadas (metodo de Welch): {n_corridas_welch}")
    print(f"Fin del transitorio: minuto {corte_min:.0f} de la simulacion")
    print(f"Promedio de clientes en el sistema L(t) (con transitorio): {prom_antes:.3f}")
    print(f"Promedio de clientes en el sistema L(t) (estado estable):  {prom_despues:.3f}")

    with pd.ExcelWriter("resultados_simulacion_parqueadero.xlsx") as writer:
        corridas[0].to_excel(writer, sheet_name="Detalle_replica_1", index=False)
        cajero_df.to_excel(writer, sheet_name="Punto1_cajeros", index=False)
        tipo_resultado.to_excel(writer, sheet_name="Punto2_tipos_usuario", index=False)
        pd.DataFrame({
            "Metrica": ["Numero de replicas", "Utilizacion promedio", "Espera promedio general (min)",
                        "Espera promedio Lento/Muy lento (min)", "Fin transitorio (minuto simulado)",
                        "Promedio L(t) con transitorio", "Promedio L(t) estado estable"],
            "Valor": [n_replicas, round(utilizacion_prom, 3), round(espera_general_prom, 3),
                      round(espera_lentos_prom, 3), round(corte_min, 0), round(prom_antes, 3), round(prom_despues, 3)],
        }).to_excel(writer, sheet_name="Resumen", index=False)

    print("\nArchivo Excel guardado: resultados_simulacion_parqueadero.xlsx")
    print("Graficas guardadas en:", OUT_DIR)
