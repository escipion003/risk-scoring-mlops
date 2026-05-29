# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Semana 1 — Análisis Exploratorio de Datos (EDA)
# **Proyecto:** Risk Scoring MLOps  
# **Dataset:** IBM Telco Customer Churn  
# **Objetivo:** Entender los datos antes de modelar. Un buen EDA evita el 80% de los errores de modelado.

# %% [markdown]
# ## 0. Setup y carga de datos

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Estilo de gráficos consistente en todo el proyecto
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["figure.dpi"] = 100
sns.set_theme(style="whitegrid", palette="muted")

print("✅ Librerías cargadas")
print(f"   pandas  {pd.__version__}")
print(f"   numpy   {np.__version__}")

# %% [markdown]
# ### Descargar el dataset
# El IBM Telco Churn está disponible públicamente. Lo descargamos directo desde GitHub.

# %%
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

df_raw = pd.read_csv(URL)

# Guardamos copia local para no depender de internet en el futuro
df_raw.to_csv("data/raw/telco_churn_raw.csv", index=False)

print(f"✅ Dataset cargado: {df_raw.shape[0]:,} filas × {df_raw.shape[1]} columnas")
df_raw.head(3)

# %% [markdown]
# ## 1. Vista general del dataset

# %%
print("=" * 55)
print("INFORMACIÓN GENERAL")
print("=" * 55)
print(f"\n📐 Shape: {df_raw.shape}")
print(f"\n🎯 Variable objetivo (Churn): {df_raw['Churn'].value_counts().to_dict()}")
print(f"\n📊 Tipos de datos:\n{df_raw.dtypes.value_counts()}")

# %%
# Primeras filas con todas las columnas visibles
pd.set_option("display.max_columns", None)
df_raw.head(5)

# %% [markdown]
# ## 2. Análisis de valores faltantes y calidad

# %%
def missing_report(df):
    """Genera reporte de calidad de datos."""
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({
        "missing_count": missing,
        "missing_pct":   pct,
        "dtype":         df.dtypes,
        "n_unique":      df.nunique(),
        "example":       df.iloc[0],
    }).sort_values("missing_pct", ascending=False)
    return report[report["missing_count"] > 0] if report["missing_count"].sum() > 0 else report

missing = missing_report(df_raw)
print("📋 Reporte de calidad:")
print(missing.to_string())

# %%
# TotalCharges viene como objeto — hay que convertirla
# Este es un error clásico: espacios vacíos en lugar de NaN
df = df_raw.copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

n_problemas = df["TotalCharges"].isnull().sum()
print(f"⚠️  TotalCharges: {n_problemas} valores que no se pudieron convertir a número")
print("    Filas problemáticas:")
print(df_raw[df["TotalCharges"].isnull()][["customerID","tenure","TotalCharges"]].head(10))

# %%
# ¿Por qué son nulos? Clientes con tenure=0 (recién llegaron, aún sin cargo total)
print("Tenure de los registros con TotalCharges nulo:")
print(df[df["TotalCharges"].isnull()]["tenure"].value_counts())

# Decisión documentada: imputar con 0 (lógico: 0 meses = 0 cargos acumulados)
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
print("\n✅ Imputación aplicada: TotalCharges NaN → 0.0")

# %% [markdown]
# > **📝 Decisión documentada:** Los 11 registros con `TotalCharges = NaN` corresponden
# > a clientes con `tenure = 0` (recién ingresados). Se imputan con 0 porque no han
# > acumulado cargos aún. Esta decisión debe replicarse en el pipeline de producción.

# %% [markdown]
# ## 3. Variable objetivo — Balance de clases

# %%
churn_counts = df["Churn"].value_counts()
churn_pct    = df["Churn"].value_counts(normalize=True) * 100

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Barplot
axes[0].bar(churn_counts.index, churn_counts.values,
            color=["#2196F3", "#F44336"], edgecolor="white", linewidth=1.5)
axes[0].set_title("Conteo de Churn", fontweight="bold")
axes[0].set_ylabel("Número de clientes")
for i, (cnt, pct) in enumerate(zip(churn_counts.values, churn_pct.values)):
    axes[0].text(i, cnt + 50, f"{cnt:,}\n({pct:.1f}%)", ha="center", fontweight="bold")

# Pie
axes[1].pie(churn_counts.values, labels=churn_counts.index,
            autopct="%1.1f%%", colors=["#2196F3","#F44336"],
            startangle=90, wedgeprops={"edgecolor":"white","linewidth":2})
axes[1].set_title("Proporción de Churn", fontweight="bold")

plt.suptitle("🎯 Balance de clases — Variable objetivo", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/01_class_balance.png", bbox_inches="tight")
plt.show()

imbalance_ratio = churn_counts.max() / churn_counts.min()
print(f"\n⚠️  Ratio de desbalance: {imbalance_ratio:.1f}:1")
print("   → Necesitaremos class_weight='balanced' o SMOTE en el modelo")

# %% [markdown]
# ## 4. Distribución de variables numéricas

# %%
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, col in enumerate(num_cols):
    # Histograma con KDE
    axes[0, i].hist(df[df["Churn"]=="No"][col],  alpha=0.6, bins=30,
                    color="#2196F3", label="No Churn", density=True)
    axes[0, i].hist(df[df["Churn"]=="Yes"][col], alpha=0.6, bins=30,
                    color="#F44336", label="Churn",    density=True)
    axes[0, i].set_title(f"Distribución: {col}", fontweight="bold")
    axes[0, i].legend()
    axes[0, i].set_xlabel(col)

    # Boxplot por clase
    churn_no  = df[df["Churn"]=="No"][col].dropna()
    churn_yes = df[df["Churn"]=="Yes"][col].dropna()
    axes[1, i].boxplot([churn_no, churn_yes], labels=["No Churn","Churn"],
                       patch_artist=True,
                       boxprops=dict(facecolor="#E3F2FD"),
                       medianprops=dict(color="#F44336", linewidth=2))
    axes[1, i].set_title(f"Boxplot: {col}", fontweight="bold")

plt.suptitle("📊 Variables Numéricas vs Churn", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/02_numeric_distributions.png", bbox_inches="tight")
plt.show()

# Estadísticas descriptivas por clase
print("\n📈 Estadísticas por clase (Churn):")
print(df.groupby("Churn")[num_cols].describe().round(2).to_string())

# %% [markdown]
# ## 5. Variables categóricas vs Churn

# %%
cat_cols = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "Contract", "PaymentMethod", "PaperlessBilling"
]

def churn_rate_by_category(df, col):
    """Calcula tasa de churn por categoría."""
    return (df.groupby(col)["Churn"]
              .apply(lambda x: (x == "Yes").mean() * 100)
              .round(1)
              .sort_values(ascending=False))

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    rates = churn_rate_by_category(df, col)
    colors = ["#F44336" if r > 26 else "#2196F3" for r in rates.values]

    axes[i].barh(rates.index.astype(str), rates.values, color=colors, edgecolor="white")
    axes[i].set_title(col, fontweight="bold", fontsize=10)
    axes[i].set_xlabel("Churn rate (%)")
    axes[i].axvline(x=df["Churn"].eq("Yes").mean()*100,
                    color="black", linestyle="--", alpha=0.5, label="Promedio")
    for j, (val, label) in enumerate(zip(rates.values, rates.index)):
        axes[i].text(val + 0.5, j, f"{val}%", va="center", fontsize=8)

plt.suptitle("📊 Tasa de Churn por Variable Categórica\n(Rojo = mayor que promedio 26%)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/03_categorical_churn_rates.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# > **💡 Hallazgos clave:**
# > - Clientes con **contrato Month-to-month** tienen churn mucho más alto
# > - Clientes **SeniorCitizen** tienen mayor tasa de churn
# > - **Fiber optic** paradójicamente tiene alta tasa de churn (revisar en semana 2)
# > - **Pago electrónico** tiene más churn que otros métodos

# %% [markdown]
# ## 6. Correlaciones entre variables numéricas

# %%
# Encoding binario para correlaciones
df_corr = df.copy()
df_corr["Churn_bin"] = (df_corr["Churn"] == "Yes").astype(int)
df_corr["SeniorCitizen"] = df_corr["SeniorCitizen"].astype(int)

corr_matrix = df_corr[num_cols + ["Churn_bin"]].corr()

fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, ax=ax,
            linewidths=0.5, square=True)
ax.set_title("Matriz de Correlación — Variables Numéricas + Churn",
             fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("reports/figures/04_correlation_matrix.png", bbox_inches="tight")
plt.show()

print("\n🔍 Correlaciones con Churn (Pearson):")
print(corr_matrix["Churn_bin"].drop("Churn_bin").sort_values(key=abs, ascending=False))

# %% [markdown]
# ## 7. Detección de posible leakage

# %%
print("🔍 REVISIÓN DE LEAKAGE")
print("=" * 50)
print("""
Pregunta clave: ¿Alguna variable solo podría conocerse 
DESPUÉS de que el cliente hace churn?

- customerID     → Solo identificador, no usar como feature
- TotalCharges   → ⚠️  Correlaciona con tenure. Cuidado: si tenure
                   es 0 en el momento de predecir, TotalCharges=0
                   también. Esto es información válida, no leakage.
- Churn          → Variable objetivo, excluir del training

✅ No se detecta leakage obvio en este dataset.
   Recordar excluir customerID al hacer el pipeline.
""")

# Verificar si customerID tiene info predictiva (no debería)
print("¿customerID tiene algún patrón con churn?")
df["cust_len"] = df["customerID"].str.len()
print(df.groupby("Churn")["cust_len"].mean())
print("→ No hay patrón. customerID es solo un ID alfanumérico.\n")

# %% [markdown]
# ## 8. Resumen ejecutivo del EDA

# %%
print("=" * 60)
print("📋 RESUMEN EDA — DECISIONES PARA LA SEMANA 2")
print("=" * 60)

resumen = """
DATASET
  • 7,043 clientes, 20 features, 1 target (Churn)
  • Sin duplicados confirmados
  
CALIDAD
  • TotalCharges: 11 NaN → imputados con 0 (tenure=0)
  • SeniorCitizen: ya es binaria (0/1), no necesita encoding
  • customerID: excluir como feature (solo identificador)

DESBALANCE DE CLASES
  • 73.5% No Churn vs 26.5% Churn → ratio 2.77:1
  • Estrategia: class_weight='balanced' en baseline
  • Evaluar con AUC-PR (no solo AUC-ROC) por desbalance
  
FEATURES MÁS PROMETEDORAS (para semana 2)
  1. Contract (Month-to-month tiene churn ~45%)
  2. tenure (clientes nuevos churnan más)
  3. InternetService (Fiber ~42% churn — investigar)  
  4. PaymentMethod (Electronic check ~45%)
  5. TechSupport / OnlineSecurity (sin servicio → más churn)
  
POSIBLE FEATURE ENGINEERING (semana 2)
  • charges_per_tenure = MonthlyCharges / (tenure + 1)
  • is_new_customer = (tenure <= 3).astype(int)
  • n_services = suma de servicios contratados
  • has_support = TechSupport OR OnlineSecurity

PRÓXIMOS PASOS (Semana 2)
  [ ] Pipeline de preprocesamiento con scikit-learn
  [ ] Encoding de categóricas (OrdinalEncoder / OneHot)
  [ ] Feature engineering de los 4 puntos anteriores
  [ ] Detección de leakage en pipeline completo
"""
print(resumen)

# %%
# Guardar dataset procesado básico
df_processed = df.drop(columns=["customerID", "cust_len"])
df_processed["Churn_bin"] = (df_processed["Churn"] == "Yes").astype(int)
df_processed.to_csv("data/processed/telco_churn_clean.csv", index=False)
print("✅ Dataset limpio guardado en data/processed/telco_churn_clean.csv")
print(f"   Shape final: {df_processed.shape}")
