import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Evaluador Lean Six Sigma", page_icon="📊", layout="centered")

st.title("📊 Evaluador Explicativo Lean Six Sigma")
st.write("""
Esta aplicación utiliza **Machine Learning** para evaluar la viabilidad de proyectos **Lean Six Sigma**  
y explica las razones detrás de cada evaluación.
""")

# ---- Dataset inicial ----
archivo = "proyectos_lean.csv"
if not os.path.exists(archivo):
    data = pd.DataFrame({
        "costo": [5000, 20000, 8000, 15000, 10000, 6000],
        "tiempo": [3, 12, 6, 10, 7, 4],
        "ahorro": [1000, 5000, 1500, 4000, 2000, 1200],
        "defectos": [5, 50, 10, 25, 12, 6],
        "viable": [1, 0, 1, 0, 1, 1]
    })
    data.to_csv(archivo, index=False)

data = pd.read_csv(archivo)

st.subheader("📁 Datos de entrenamiento actuales")
st.dataframe(data)

# ---- Entrenamiento ----
X = data[["costo", "tiempo", "ahorro", "defectos"]]
y = data["viable"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
modelo = DecisionTreeClassifier(random_state=0)
modelo.fit(X_train, y_train)
pred = modelo.predict(X_test)
acc = accuracy_score(y_test, pred)
st.info(f"Precisión del modelo actual: **{acc*100:.2f}%**")

# ---- Valores promedio del dataset (para explicar) ----
promedios = X.mean()

# ---- Evaluar nuevo proyecto ----
st.subheader("🧠 Evaluar nuevo proyecto")
costo = st.number_input("Costo del proyecto ($)", min_value=1000, max_value=100000)
tiempo = st.number_input("Duración estimada (meses)", min_value=1, max_value=60)
ahorro = st.number_input("Ahorro estimado ($)", min_value=100, max_value=100000)
defectos = st.number_input("Defectos actuales detectados", min_value=0, max_value=1000)

if st.button("Evaluar Proyecto"):
    nuevo = pd.DataFrame([[costo, tiempo, ahorro, defectos]],
                         columns=["costo", "tiempo", "ahorro", "defectos"])
    prediccion = modelo.predict(nuevo)[0]

    # ---- Generar explicación ----
    explicacion = []
    if costo > promedios["costo"] * 1.2:
        explicacion.append("💸 El costo es alto respecto al promedio general.")
    elif costo < promedios["costo"] * 0.8:
        explicacion.append("✅ El costo es bajo, lo que favorece la viabilidad.")

    if ahorro < promedios["ahorro"] * 0.8:
        explicacion.append("⚠️ El ahorro esperado es menor que el promedio de proyectos exitosos.")
    else:
        explicacion.append("💰 El ahorro proyectado es adecuado o superior al promedio.")

    if defectos > promedios["defectos"] * 1.2:
        explicacion.append("❌ Hay demasiados defectos, lo que impacta la calidad del proceso.")
    else:
        explicacion.append("✅ El nivel de defectos está dentro de límites aceptables.")

    if tiempo > promedios["tiempo"] * 1.3:
        explicacion.append("🕒 El tiempo estimado es mayor al promedio, lo que podría afectar el ROI.")
    else:
        explicacion.append("⏱️ El tiempo es razonable comparado con otros proyectos.")

    st.divider()
    if prediccion == 1:
        st.success("✅ El proyecto **ES VIABLE** para Lean Six Sigma.")
    else:
        st.error("❌ El proyecto **NO ES VIABLE** para Lean Six Sigma.")

    st.write("### 🔍 Explicación del resultado:")
    for e in explicacion:
        st.write("-", e)

# ---- Retroalimentar modelo ----
st.subheader("➕ Añadir nuevo dato (retroalimentación)")
with st.form("nuevo_dato"):
    costo_n = st.number_input("Costo ($)", min_value=1000, max_value=100000, key="n1")
    tiempo_n = st.number_input("Tiempo (meses)", min_value=1, max_value=60, key="n2")
    ahorro_n = st.number_input("Ahorro ($)", min_value=100, max_value=100000, key="n3")
    defectos_n = st.number_input("Defectos", min_value=0, max_value=1000, key="n4")
    viable_n = st.selectbox("¿Es viable?", [1, 0], format_func=lambda x: "Sí" if x==1 else "No")
    enviar = st.form_submit_button("Guardar y reentrenar modelo")

if enviar:
    nuevo = pd.DataFrame([[costo_n, tiempo_n, ahorro_n, defectos_n, viable_n]],
                         columns=["costo", "tiempo", "ahorro", "defectos", "viable"])
    data = pd.concat([data, nuevo], ignore_index=True)
    data.to_csv(archivo, index=False)
    st.success("✅ Nuevo dato agregado y modelo actualizado.")
    st.rerun()

# ---- Gráfico simple ----
st.subheader("📈 Distribución de proyectos")
fig, ax = plt.subplots()
data["viable"].value_counts().plot(kind="bar", color=["green", "red"], ax=ax)
ax.set_title("Proyectos Viables vs No Viables")
ax.set_xlabel("Categoría")
ax.set_ylabel("Cantidad")
st.pyplot(fig)
