import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
import pandas as pd

from funciones_markov import *

st.set_page_config(page_title="Sistema Markov", layout="wide")

st.title("📊 Sistema de Monitoreo Predictivo de Incidentes de Software")

st.header("Parte I: Cadena de Markov Regular")

# Datos iniciales

frecuencias = [

    [140,40,10,10],

    [70,80,30,20],

    [30,50,90,30],

    [120,40,10,30]

]

estados = ["N","A","F","M"]

P = matriz_transicion(frecuencias)

st.subheader("🔥 Mapa de calor de la matriz de transición")

fig3, ax3 = plt.subplots()

im = ax3.imshow(P)

ax3.set_title("Matriz de transición (calor)")

ax3.set_xticks(range(len(estados)))

ax3.set_yticks(range(len(estados)))

ax3.set_xticklabels(estados)

ax3.set_yticklabels(estados)

plt.colorbar(im)

st.pyplot(fig3)

st.subheader("Matriz de transición P")

st.dataframe(pd.DataFrame(P,index=estados,columns=estados).round(2))

P2 = matriz_n_pasos(P,2)

st.subheader("Matriz P²")

st.dataframe(pd.DataFrame(P2,index=estados,columns=estados).round(2))

pi0 = np.array([0.50,0.25,0.15,0.10])

pi1 = distribucion_futura(pi0,P,1)

pi2 = distribucion_futura(pi0,P,2)

st.subheader("📈 Evolución de estados (1 mes vs 2 meses)")

fig2, ax2 = plt.subplots()

labels = ["Normal","Alerta","Falla","Mantenimiento"]

ax2.plot(labels, pi1, marker="o", label="1 mes")
ax2.plot(labels, pi2, marker="o", label="2 meses")

ax2.set_ylabel("Probabilidad")

ax2.legend()

ax2.set_title("Evolución de estados del sistema")

st.pyplot(fig2)

st.subheader("Distribución después de 1 mes")

st.write(np.round(pi1,4))

st.subheader("Distribución después de 2 meses")

st.write(np.round(pi2,4))

pi_est = vector_estacionario(P)

st.subheader("📊 Gráfico del vector estacionario")

fig, ax = plt.subplots()

estados = ["Normal","Alerta","Falla","Mantenimiento"]

ax.bar(estados, pi_est)

ax.set_ylabel("Probabilidad")

ax.set_title("Distribución estacionaria de estados")

st.pyplot(fig)

st.subheader("Vector estacionario")

st.write(np.round(pi_est,4))

st.subheader("Interpretación")

st.success("""
53% Normal

26% Alerta

13% Falla

8% Mantenimiento
""")

st.header("Parte II: Cadena de Markov absorbente")

frecuencias_abs = [

    [100,0,0,0],

    [10,120,20,50],

    [0,0,100,0],

    [40,50,30,80]

]

P_abs = matriz_transicion(frecuencias_abs)

nuevo_orden = [1,3,0,2]

P_can = P_abs[np.ix_(nuevo_orden,nuevo_orden)]

Q = P_can[0:2,0:2]

R = P_can[0:2,2:4]

N = matriz_fundamental(Q)

B = probabilidades_absorcion(N,R)

st.subheader("Matriz Q")

st.dataframe(pd.DataFrame(Q).round(2))

st.subheader("Matriz R")

st.dataframe(pd.DataFrame(R).round(2))

st.subheader("Matriz N")

st.dataframe(pd.DataFrame(N).round(2))

st.subheader("Matriz B")

st.dataframe(pd.DataFrame(B).round(2))

st.subheader("Interpretación de absorción")

st.info("""
Si inicia en Normal:

45.07% termina en degradación crítica.

54.93% termina cerrado.

Si inicia en Alerta:

52.11% termina en degradación crítica.

47.89% termina cerrado.
""")

st.subheader("Recomendación operativa")

st.warning("""
- Priorizar módulos en alerta.

- Reforzar el mantenimiento preventivo.

- Implementar monitoreo automático.

- Revisar periódicamente el código de módulos críticos.
""")