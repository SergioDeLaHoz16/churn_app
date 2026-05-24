# 📊 Customer Churn Prediction - Web Application

Una aplicación web interactiva para predecir la **deserción de clientes (churn)** en servicios de telecomunicaciones. Construida con **Flask**, **Plotly** y modelos de Machine Learning, siguiendo la metodología **CRISP-DM**.

## 🎯 Descripción

Esta aplicación permite:
- 🔮 **Predicción de Churn**: Predecir si un cliente abandonará el servicio
- 📈 **Análisis Exploratorio**: Visualizar patrones de churn en el dataset
- 🎨 **Dashboard Interactivo**: Gráficos dinámicos con Plotly
- 📊 **Segmentación**: Análisis de clientes por diferentes criterios
- 🤖 **Múltiples Modelos**: Comparación entre Random Forest y Regresión Logística

## 🏗️ Estructura del Proyecto

```
churn_app/
├── app.py                              # Aplicación principal Flask
├── requirements.txt                    # Dependencias del proyecto
├── README.md                           # Este archivo
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset original
│   └── app_data.json                  # Datos configurables de la app
│
├── models/
│   ├── modelo_rf.pkl                 # Modelo Random Forest entrenado
│   ├── modelo_lr.pkl                 # Modelo Logistic Regression entrenado
│   ├── scaler.pkl                    # Escalador StandardScaler
│   └── features.pkl                  # Lista de features utilizadas
│
├── templates/
│   ├── base.html                     # Template base (header, navegación)
│   ├── dashboard.html                # Dashboard de análisis
│   ├── modelos.html                  # Comparación de modelos
│   ├── prediccion.html               # Formulario de predicción
│   └── segmentacion.html             # Segmentación de clientes
│
└── static/
    ├── css/
    │   └── style.css                 # Estilos personalizados
    └── js/
        └── script.js                 # Scripts interactivos
```

## 📋 Requisitos Previos

- **Python 3.8+**
- **pip** (gestor de paquetes de Python)
- Opcional: **virtualenv** o **conda** para entorno virtual

## 🚀 Instalación y Ejecución

### 1️⃣ Clonar o descargar el proyecto

```bash
cd e:\Proyectos\Web\churn_app
```

### 2️⃣ Crear un entorno virtual (recomendado)

```bash
# En Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1

# O en cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3️⃣ Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4️⃣ Ejecutar la aplicación

```bash
python app.py
```

La aplicación estará disponible en:
- **URL Local**: http://localhost:5000

## 📦 Dependencias

| Paquete | Versión | Descripción |
|---------|---------|-------------|
| **Flask** | ≥2.3.0 | Framework web |
| **pandas** | ≥1.5.0 | Manipulación de datos |
| **numpy** | ≥1.24.0 | Cálculos numéricos |
| **scikit-learn** | ≥1.2.0 | Modelos de ML |
| **plotly** | ≥5.17.0 | Visualizaciones interactivas |

## 🎨 Características Principales

### 📊 Dashboard
- Visualización de tasas de churn por segmento
- Análisis de ingresos y clientes
- Distribuciones demográficas
- Gráficos interactivos con Plotly

### 🔮 Predicción Individual
- Formulario para ingresar datos del cliente
- Predicción con Random Forest y Logistic Regression
- Probabilidad y confianza de churn
- Explicación basada en features

### 🎯 Modelos
- **Random Forest**: Mayor precisión, mejor para datos complejos
- **Logistic Regression**: Interpretabilidad clara de coefficients
- Comparación directa entre modelos
- Métricas de desempeño

### 👥 Segmentación
- Análisis por categoría de cliente
- Patrones de comportamiento
- Identificación de grupos de riesgo
- Recomendaciones por segmento

## 🔧 Configuración

El archivo `data/app_data.json` contiene configuraciones de la aplicación:
- Colores y paleta corporativa
- Umbrales de riesgo
- Etiquetas de categorías
- Parámetros de visualización

## 🚦 Rutas de la Aplicación

| Ruta | Método | Descripción |
|------|--------|-------------|
| `/` | GET | Dashboard principal |
| `/modelos` | GET | Comparación de modelos |
| `/prediccion` | GET/POST | Formulario y predicción |
| `/segmentacion` | GET | Análisis de segmentación |
| `/api/prediccion` | POST | Endpoint para predicción (JSON) |

## 💡 Uso Típico

1. **Exploración**: Accede a `/` para ver el dashboard general
2. **Análisis de Modelos**: Visita `/modelos` para comparar desempeño
3. **Predicción**: En `/prediccion`, ingresa datos de un cliente y obtén predicción
4. **Segmentación**: Analiza patrones en `/segmentacion`

## 🛠️ Desarrollo

Para modificar o extender la aplicación:

```python
# Cambiar puerto (en app.py)
app.run(debug=True, port=8000)

# Agregar nuevas rutas
@app.route('/nueva-ruta')
def nueva_funcion():
    return render_template('nueva_plantilla.html')
```

## ⚠️ Notas Importantes

- Los modelos (`*.pkl`) deben estar presentes en la carpeta `models/`
- El dataset debe estar en `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Se requiere conexión a internet para cargar librerías CDN de Plotly
- La aplicación usa `debug=True` por defecto (cambiar para producción)

## 📝 Metodología

La aplicación implementa **CRISP-DM** (Cross Industry Standard Process for Data Mining):
- **Business Understanding**: Predicción de churn
- **Data Understanding**: Exploración del dataset
- **Data Preparation**: Escalado y transformación
- **Modeling**: Random Forest + Logistic Regression
- **Evaluation**: Métricas de desempeño
- **Deployment**: Aplicación web

---