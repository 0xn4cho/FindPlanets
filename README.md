# FindPlanets

> **Proyecto personal de estudio — en desarrollo y no terminado.**

Este repositorio es un espacio de aprendizaje personal para explorar clasificadores de aprendizaje automático aplicados a la búsqueda de exoplanetas. No representa una herramienta científica final ni un análisis validado; el código, las pruebas y la documentación pueden cambiar a medida que avance el estudio.

Utiliza el catálogo de Objetos de Interés de Kepler (`cumulative.csv`), publicado por la NASA, con el fin de distinguir entre planetas confirmados, falsos positivos y candidatos.

El script `kepler-exoplanet-classifier.py` carga el conjunto de datos, selecciona variables físicas y observacionales relevantes —como período orbital, radio estimado, profundidad del tránsito y propiedades de la estrella— y sirve como base para experimentar con distintos clasificadores.

## Requisitos

- Python 3
- pandas
- scikit-learn
- xgboost

Instala las dependencias con:

```bash
pip install pandas scikit-learn xgboost
```

## Ejecución

Mantén `cumulative.csv` en la misma carpeta que el script y ejecuta:

```bash
python kepler-exoplanet-classifier.py
```

El propósito del repositorio es exclusivamente educativo: comparar enfoques de clasificación y comprender el flujo de preparación de datos y evaluación de modelos en un problema científico real. Aún faltan mejoras, validaciones y resultados documentados.
