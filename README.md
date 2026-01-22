# Hackathon epm

Reto por parte de EPM para la predicción de anomalías en la red de gas.

## Descripción del Proyecto

Este proyecto utiliza técnicas avanzadas de análisis de datos y aprendizaje automático para identificar anomalías en la red de distribución de gas de EPM. El objetivo es detectar patrones y comportamientos inusuales en el flujo de gas para permitir una gestión más eficiente y segura de la infraestructura.

## Funcionalidades

- **Predicción de Anomalías**: Modelos de machine learning para detectar anomalías en tiempo real en la red de gas
- **Análisis Exploratorio de Datos**: Análisis detallado de variables por válvula con visualizaciones interactivas
- **Procesamiento de Datos**: Scripts para la preparación y transformación de datos de múltiples fuentes
- **Exportación de Resultados**: Generación de reportes y exportación en diversos formatos (CSV, HTML, TXT)

## Estructura del Proyecto

```
Hackathon_epm/
├── data/                          # Datos fuente del proyecto
│   ├── Balances/                  # Datos de balance por válvula
│   ├── Variables_macromedicion/   # Variables de macromedición
│   └── Variables_Usuarios/        # Datos de usuarios
│
├── procesamiento/                 # Scripts de preparación y limpieza de datos
│   ├── balance.ipynb
│   ├── columnas.ipynb
│   ├── variables_macromedicion.ipynb
│   └── variables_Usuarios.ipynb
│
├── analisis de datos/             # Análisis exploratorio y modelos
│   ├── analisis_valvula[1-5].ipynb
│   ├── exports/                   # Resultados de análisis
│   └── valvula_1/                 # Visualizaciones HTML
│
├── pruebas/                       # Scripts de prueba y validación
│   └── valvula1_prediccion.ipynb
│
├── Información/                   # Documentación adicional
│   ├── caso de uso macromedicion.txt
│   └── notas.txt
│
├── build_dataset.py               # Script para construir datasets
├── requirements.txt               # Dependencias del proyecto
├── setup.py / setup.sh / setup.bat # Scripts de configuración
└── README.md                      # Este archivo
```

## Instalación

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
source setup.sh
```

### Windows

```bash
python3 -m venv .venv
.venv\Scripts\activate
setup.bat
```

## Requisitos

- Python 3.7+
- Librerías especificadas en `requirements.txt`

Instale las dependencias después de activar el entorno virtual:

```bash
pip install -r requirements.txt
```

## Uso del Proyecto

### 1. Preparación de Datos
Ejecute los notebooks en la carpeta `procesamiento/` para limpiar y preparar los datos:
- `balance.ipynb`: Procesa datos de balance
- `variables_macromedicion.ipynb`: Procesa variables de macromedición
- `variables_Usuarios.ipynb`: Procesa datos de usuarios

### 2. Análisis Exploratorio
Use los notebooks en `analisis de datos/` para explorar datos por válvula y generar visualizaciones.

### 3. Construcción de Dataset
```bash
python build_dataset.py
```

### 4. Modelos y Predicciones
Ejecute los notebooks en `pruebas/` para entrenar modelos y realizar predicciones.

## Fuentes de Datos

- **Balances**: Archivo Balances.csv con datos de balance por válvula
- **Datos de Entrada**: Variables operacionales principales
- **Macromedición**: Variables de telemedición de EPM
- **Usuarios**: Información de usuarios conectados a la red


