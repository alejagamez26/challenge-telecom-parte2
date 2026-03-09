# 🤖 Telecom X — Parte 2: Predicción de Cancelación de Clientes (Churn)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![Imbalanced-learn](https://img.shields.io/badge/Imbalanced--learn-0.11+-yellow)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-orange?logo=googlecolab)
![Status](https://img.shields.io/badge/Estado-Completado-brightgreen)

---

## 📌 Propósito del Análisis

Con base en el análisis exploratorio realizado en la Parte 1, esta segunda etapa tiene como
objetivo construir **modelos predictivos de Machine Learning** capaces de anticipar qué
clientes tienen mayor probabilidad de cancelar su servicio en Telecom X.

**Objetivo principal:** Predecir el *churn* (evasión) de clientes a partir de variables
relevantes identificadas en el EDA, permitiendo al equipo comercial tomar acciones
proactivas de retención antes de que ocurra la cancelación.

**Preguntas que responde este proyecto:**
- ¿Qué variables predicen mejor la cancelación?
- ¿Qué modelo clasifica con mayor precisión a los clientes en riesgo?
- ¿Cómo se puede actuar estratégicamente con esta información?

---

## 🗂️ Estructura del Proyecto

```
telecom-x-churn/
│
├── datos/
│   ├── TelecomX_Data.json              # Datos originales desde la API
│   └── datos_tratados.csv             # Dataset limpio exportado de la Parte 1
│
├── notebooks/
│   ├── TelecomX_Parte1_EDA.ipynb      # Análisis exploratorio (Parte 1)
│   └── TelecomX_Parte2_ML.ipynb       # Modelos predictivos (Parte 2)
│
├── README.md                          # Documentación Parte 1
└── README_Parte2.md                   # Documentación Parte 2 (este archivo)
```

---

## 🔄 Pipeline del Proyecto

```
Cargar datos  →  Preprocesamiento  →  Balanceo (SMOTE)  →  Estandarización
      ↓
División Train/Test  →  Entrenamiento  →  Evaluación  →  Interpretación
```

---

## 🧹 Preparación de los Datos

### Variables del Dataset

| Tipo | Variables |
|---|---|
| **Numéricas continuas** | `meses_contrato`, `cargo_mensual`, `cargo_total`, `Cuentas_Diarias` |
| **Categóricas** | `genero`, `servicio_internet`, `tipo_contrato`, `metodo_pago` |
| **Binarias (0/1)** | `pareja`, `dependientes`, `adulto_mayor`, `servicio_telefono`, `multiples_lineas`, `seguridad_online`, `respaldo_online`, `proteccion_dispositivo`, `soporte_tecnico`, `streaming_tv`, `streaming_peliculas`, `factura_digital` |
| **Variable objetivo** | `evasion` (0 = no canceló / 1 = canceló) |

### Etapas de Preparación

| Etapa | Detalle | Justificación |
|---|---|---|
| **Eliminación de columnas** | Se eliminó `id_cliente` | No aporta valor predictivo |
| **Codificación** | One-Hot Encoding (`pd.get_dummies`) en 4 variables categóricas | Compatibilidad con algoritmos de ML |
| **Balanceo de clases** | SMOTE — de 73.5%/26.5% a 50%/50% | Evitar sesgo hacia la clase mayoritaria |
| **Estandarización** | `StandardScaler` en variables numéricas continuas | Requerido por Regresión Logística |
| **División** | 80% entrenamiento / 20% prueba con `stratify=y` | Mantener proporción de clases en ambos sets |

> 💡 Se mantuvieron dos versiones del dataset:
> - **`X_bal`** — para modelos basados en árboles (Random Forest)
> - **`X_bal_scaled`** — para modelos sensibles a escala (Regresión Logística)

---

## 🤖 Modelos Entrenados

### Modelo 1 — Regresión Logística
- **Normalización:** ✅ Sí (`StandardScaler`)
- **Parámetros:** `max_iter=1000`, `random_state=42`
- **Por qué:** Modelo lineal, interpretable, ideal como línea base

### Modelo 2 — Random Forest
- **Normalización:** ❌ No requerida
- **Parámetros:** `n_estimators=100`, `random_state=42`
- **Por qué:** Robusto, maneja no-linealidad, provee importancia de variables

---

## 📈 Resultados y Métricas

| Métrica | Regresión Logística | Random Forest |
|---|---|---|
| Exactitud (Train) | 77.57% | 99.86% |
| Exactitud (Test) | 76.86% | 86.23% |
| Overfitting | ✅ No | 🔴 Sí |

### Diagnóstico

- **Regresión Logística:** Train ≈ Test → modelo bien ajustado y generalizable
- **Random Forest:** Train >> Test → overfitting, aprende de memoria el entrenamiento

> Para producción se recomienda ajustar hiperparámetros de Random Forest
> (`max_depth`, `min_samples_leaf`) o explorar XGBoost como alternativa.

---

## 🔍 Insights — Variables más Relevantes

### 🔴 Factores que AUMENTAN la probabilidad de cancelación

| Factor | Evidencia |
|---|---|
| Contrato mes a mes | Coeficiente positivo alto (RL) / Alta importancia (RF) |
| Cargo mensual elevado | Clientes que pagan más por mes se van antes |
| Pocos meses de contrato | La mayoría cancela en los primeros meses |
| Servicio de Fibra óptica | Alta evasión pese a ser servicio premium |
| Cheque electrónico | Método de pago con mayor tasa de cancelación |

### 🟢 Factores que REDUCEN la probabilidad de cancelación

| Factor | Evidencia |
|---|---|
| Contrato anual o bianual | Coeficiente negativo fuerte (RL) |
| Mayor antigüedad | A más meses de contrato, menor riesgo |
| Soporte técnico y seguridad online | Más comprometidos con el servicio |
| Pago automático | Transferencia o tarjeta asociados a mayor retención |

---

## 💡 Recomendaciones Estratégicas

| # | Acción | Impacto esperado |
|---|---|---|
| 1 | Programa de fidelización en los primeros 3 meses | Reducir cancelaciones tempranas |
| 2 | Descuentos para migrar a contratos anuales | Reducir churn mes a mes |
| 3 | Revisar pricing de Fibra óptica | Reducir evasión en segmento premium |
| 4 | Incentivar pagos automáticos con beneficios | Reducir churn por método de pago |
| 5 | Incluir soporte técnico en el plan base | Aumentar retención general |
| 6 | Implementar modelo en producción con alertas tempranas | Acciones proactivas de retención |

---

## ▶️ Instrucciones para Ejecutar el Notebook

### Requisitos — Instalar librerías

```bash
pip install pandas matplotlib seaborn scikit-learn imbalanced-learn
```

En Google Colab ejecuta en una celda:

```python
!pip install imbalanced-learn -q
```

### Pasos para ejecutar en Google Colab

1. Abre [Google Colab](https://colab.research.google.com/)
2. Ve a **Archivo → Subir notebook** y sube `TelecomX_Parte2_ML.ipynb`
3. Sube el archivo `datos_tratados.csv` usando el botón 📁 del panel izquierdo
4. Ejecuta las celdas en orden con `Shift + Enter` o ve a **Runtime → Run all**

### Cargar los datos tratados

```python
import pandas as pd

df = pd.read_csv("datos_tratados.csv")
print(df.shape)
```

---

## 🛠️ Tecnologías Utilizadas

- **Python 3.10+**
- **Pandas** — manipulación de datos
- **Matplotlib / Seaborn** — visualizaciones
- **Scikit-learn** — modelos, métricas y preprocesamiento
- **Imbalanced-learn** — balanceo de clases con SMOTE
- **Google Colab** — entorno de ejecución

---

## 👤 Autor

Análisis realizado como parte del programa de formación en Data Science.
**Telecom X — Challenge 2 / Parte 2** 🚀
