# Risk Scoring MLOps

Sistema de scoring de riesgo de churn en seguros con pipeline MLOps completo.

## Stack
Python · XGBoost · MLflow · FastAPI · Docker · GitHub Actions · AWS

## Estructura
```
├── data/          # Datos (raw no se sube a git)
├── notebooks/     # EDA y experimentos
├── src/           # Código de producción
│   ├── features/  # Feature engineering
│   ├── models/    # Entrenamiento y evaluación
│   ├── api/       # FastAPI
│   └── monitoring/# Drift detection
├── tests/         # Tests unitarios
├── docker/        # Dockerfile y compose
└── reports/       # Figuras y reportes
```

## Setup
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Semana actual
- [x] Semana 1: Setup y EDA
