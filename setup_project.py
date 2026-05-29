"""
setup_project.py
Corre este script UNA sola vez para crear la estructura completa del proyecto.
Uso: python setup_project.py
"""

import os

# ── Estructura de carpetas ────────────────────────────────────────────────────
FOLDERS = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "src/features",
    "src/models",
    "src/api",
    "src/monitoring",
    "tests",
    "mlruns",          # MLflow local
    "reports/figures",
    "docker",
]

# ── Archivos base vacíos ──────────────────────────────────────────────────────
FILES = {
    "src/__init__.py": "",
    "src/features/__init__.py": "",
    "src/models/__init__.py": "",
    "src/api/__init__.py": "",
    "src/monitoring/__init__.py": "",
    "tests/__init__.py": "",
    ".env": "# Variables de entorno\nMLFLOW_TRACKING_URI=./mlruns\n",
    ".gitignore": (
        "# Python\n__pycache__/\n*.py[cod]\n*.egg-info/\n.eggs/\n"
        "# Entornos\nvenv/\n.env\n*.env\n"
        "# Data (no subir datos crudos a GitHub)\ndata/raw/\ndata/external/\n"
        "# MLflow\nmlruns/\n"
        "# Notebooks checkpoints\n.ipynb_checkpoints/\n"
        "# OS\n.DS_Store\nThumbs.db\n"
    ),
    "README.md": (
        "# Risk Scoring MLOps\n\n"
        "Sistema de scoring de riesgo de churn en seguros con pipeline MLOps completo.\n\n"
        "## Stack\n"
        "Python · XGBoost · MLflow · FastAPI · Docker · GitHub Actions · AWS\n\n"
        "## Estructura\n"
        "```\n"
        "├── data/          # Datos (raw no se sube a git)\n"
        "├── notebooks/     # EDA y experimentos\n"
        "├── src/           # Código de producción\n"
        "│   ├── features/  # Feature engineering\n"
        "│   ├── models/    # Entrenamiento y evaluación\n"
        "│   ├── api/       # FastAPI\n"
        "│   └── monitoring/# Drift detection\n"
        "├── tests/         # Tests unitarios\n"
        "├── docker/        # Dockerfile y compose\n"
        "└── reports/       # Figuras y reportes\n"
        "```\n\n"
        "## Setup\n"
        "```bash\n"
        "python -m venv venv\n"
        "source venv/bin/activate  # Windows: venv\\Scripts\\activate\n"
        "pip install -r requirements.txt\n"
        "```\n\n"
        "## Semana actual\n"
        "- [x] Semana 1: Setup y EDA\n"
    ),
}

def main():
    print("🚀 Creando estructura del proyecto Risk Scoring MLOps...\n")

    # Crear carpetas
    for folder in FOLDERS:
        os.makedirs(folder, exist_ok=True)
        print(f"  ✅ {folder}/")

    print()

    # Crear archivos
    for path, content in FILES.items():
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"  📄 {path}")
        else:
            print(f"  ⏭️  {path} (ya existe, no se sobreescribe)")

    print("\n✨ Estructura lista. Siguiente paso:")
    print("   1. python -m venv venv")
    print("   2. venv\\Scripts\\activate  (Windows) / source venv/bin/activate (Mac/Linux)")
    print("   3. pip install -r requirements.txt")
    print("   4. jupyter notebook notebooks/01_eda.ipynb")

if __name__ == "__main__":
    main()
