# Databricks notebook source
# MAGIC %md
# MAGIC # Feature Versioning: Evolving Without Breaking Production
# MAGIC **Your question:** How to create multiple versions of a feature without breaking existing models?
# MAGIC
# MAGIC **Answer:** Column-based versioning. Existing models read their columns, new models read new columns.

# COMMAND ----------

# MAGIC %pip install mlflow scikit-learn --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from pyspark.sql import SparkSession
import pandas as pd
import numpy as np

mlflow.set_registry_uri("databricks-uc")
spark = SparkSession.builder.getOrCreate()

CATALOG = dbutils.widgets.get("catalog") if "dbutils" in dir() else "main"
SCHEMA = dbutils.widgets.get("schema") if "dbutils" in dir() else "insurance"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Current Feature Table with `risk_score_v1`
# MAGIC This is what your production pricing model uses today.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT policyholder_id, age, tenure_years, total_claims_count, risk_score_v1, credit_score
# MAGIC FROM ${catalog}.${schema}.risk_features
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Current schema — note risk_score_v1
# MAGIC DESCRIBE ${catalog}.${schema}.risk_features

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Add `risk_score_v2` — New Column, Old Column Stays
# MAGIC Improved calculation. The v1 column stays unchanged. Every model reading v1 continues to work.

# COMMAND ----------

# Add risk_score_v2 column if it doesn't exist yet
try:
    spark.sql(f"ALTER TABLE {CATALOG}.{SCHEMA}.risk_features ADD COLUMNS (risk_score_v2 DOUBLE COMMENT 'Improved risk score v2')")
    print("Added risk_score_v2 column")
except Exception as e:
    if "already exists" in str(e).lower():
        print("risk_score_v2 column already exists — continuing")
    else:
        raise

# COMMAND ----------

# Populate v2 with improved calculation
from pyspark.sql.functions import col, when, exp, lit, least, greatest

df = spark.table(f"{CATALOG}.{SCHEMA}.risk_features")

# v2: improved formula with recency decay and claim frequency weighting
df_updated = df.withColumn(
    "risk_score_v2",
    least(lit(1.0), greatest(lit(0.0),
        # Base risk from claim frequency (normalized by tenure)
        (col("total_claims_count") / greatest(col("tenure_years"), lit(1))) * 0.25 +
        # Credit score component (inverted, normalized)
        (1 - col("credit_score") / 850) * 0.15 +
        # Recency decay: more recent claims = higher risk
        exp(-col("months_since_last_claim") / 12.0) * 0.25 +
        # Claim severity component
        least(col("avg_claim_amount") / 300000, lit(1.0)) * 0.20 +
        # Age risk curve (higher for young and elderly)
        when((col("age") < 25) | (col("age") > 70), 0.15).otherwise(0.05)
    ))
)

df_updated.write.mode("overwrite").option("mergeSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.risk_features")

# Show both versions side by side
display(
    spark.sql(f"""
        SELECT policyholder_id, age, tenure_years, total_claims_count,
               risk_score_v1, risk_score_v2,
               ROUND(risk_score_v2 - risk_score_v1, 4) as score_delta
        FROM {CATALOG}.{SCHEMA}.risk_features
        ORDER BY ABS(risk_score_v2 - risk_score_v1) DESC
        LIMIT 15
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Both Models Coexist — No Conflict
# MAGIC Model A reads `risk_score_v1`. Model B reads `risk_score_v2`. Same table, different columns.

# COMMAND ----------

# Load data
df = spark.table(f"{CATALOG}.{SCHEMA}.risk_features").toPandas()
policies = spark.table(f"{CATALOG}.{SCHEMA}.policies").toPandas()
merged = df.merge(
    policies.groupby("policyholder_id").agg({"annual_premium": "mean"}).reset_index(),
    on="policyholder_id", how="inner"
)

target = "annual_premium"
y = merged[target].fillna(0)
base_features = ["age", "tenure_years", "total_claims_count", "avg_claim_amount",
                 "months_since_last_claim", "policy_count", "credit_score", "vehicle_age_years"]

# Model A: trained on v1 features (existing production model)
X_v1 = merged[base_features + ["risk_score_v1"]].fillna(0)
X_train_v1, X_test_v1, y_train, y_test = train_test_split(X_v1, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="pricing_model_A_v1_features"):
    model_a = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model_a.fit(X_train_v1, y_train)
    rmse_a = np.sqrt(np.mean((model_a.predict(X_test_v1) - y_test) ** 2))
    mlflow.log_metric("rmse", rmse_a)
    mlflow.log_param("risk_score_version", "v1")
    print(f"Model A (risk_score_v1): RMSE = {rmse_a:,.0f} NOK")

# Model B: trained on v2 features (challenger)
X_v2 = merged[base_features + ["risk_score_v2"]].fillna(0)
X_train_v2, X_test_v2, _, _ = train_test_split(X_v2, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="pricing_model_B_v2_features"):
    model_b = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model_b.fit(X_train_v2, y_train)
    rmse_b = np.sqrt(np.mean((model_b.predict(X_test_v2) - y_test) ** 2))
    mlflow.log_metric("rmse", rmse_b)
    mlflow.log_param("risk_score_version", "v2")
    print(f"Model B (risk_score_v2): RMSE = {rmse_b:,.0f} NOK")

print(f"\nImprovement: {((rmse_a - rmse_b) / rmse_a * 100):+.1f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC Both models deployed — A in production, B in shadow mode.
# MAGIC Same feature table, different columns, **no conflict**.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: FeatureFunctions — Compute Features On-Demand
# MAGIC Alternative pattern: instead of precomputing, define a Python function that computes
# MAGIC the feature at serving time. Version the function, not the data.

# COMMAND ----------

# FeatureFunction example — this is a conceptual demonstration
# In production, you'd register this as a UC function

import math

def compute_dynamic_risk_v3(claim_count: int, months_since_claim: int, credit_score: int) -> float:
    """
    v3 risk score: computed at serving time.
    Can incorporate real-time signals (market conditions, external data).
    """
    frequency_risk = min(claim_count / 5.0, 1.0) * 0.30
    recency_risk = math.exp(-months_since_claim / 12.0) * 0.30
    credit_risk = (1 - credit_score / 850) * 0.20
    base_risk = 0.20  # Can be dynamic based on market conditions
    return min(1.0, max(0.0, frequency_risk + recency_risk + credit_risk + base_risk))

# Test it
test_cases = [
    (5, 2, 480),   # High risk: many claims, recent, low credit
    (1, 24, 780),  # Low risk: few claims, old, high credit
    (3, 6, 600),   # Medium risk
]

print("FeatureFunction v3 — Dynamic Risk Score (computed at serving time)")
print(f"{'Claims':>8} {'Months':>8} {'Credit':>8} {'Risk v3':>10}")
print("-" * 40)
for claims, months, credit in test_cases:
    risk = compute_dynamic_risk_v3(claims, months, credit)
    print(f"{claims:>8} {months:>8} {credit:>8} {risk:>10.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4b: Use FeatureFunction in Model Scoring
# MAGIC Now let's use this function as a feature in an actual model pipeline.
# MAGIC The function computes `risk_v3` at scoring time — no precomputation needed.

# COMMAND ----------

# Register it as a Spark UDF so we can use it in DataFrames
from pyspark.sql.functions import udf, col
from pyspark.sql.types import DoubleType

compute_risk_udf = udf(compute_dynamic_risk_v3, DoubleType())

# Load our feature table and compute risk_v3 on the fly
df = spark.table(f"{CATALOG}.{SCHEMA}.risk_features")

df_with_v3 = df.withColumn(
    "risk_score_v3",
    compute_risk_udf(col("total_claims_count"), col("months_since_last_claim"), col("credit_score"))
)

# Show all three versions side by side
print("All three risk score versions — v1 (precomputed), v2 (precomputed), v3 (computed on-the-fly):")
df_with_v3.select(
    "policyholder_id", "total_claims_count", "months_since_last_claim", "credit_score",
    "risk_score_v1", "risk_score_v2", "risk_score_v3"
).orderBy(col("risk_score_v3").desc()).show(10)

# COMMAND ----------

# Train Model C using risk_score_v3 (computed at scoring time)
df_pandas = df_with_v3.toPandas()
policies = spark.table(f"{CATALOG}.{SCHEMA}.policies").toPandas()
merged = df_pandas.merge(
    policies.groupby("policyholder_id").agg({"annual_premium": "mean"}).reset_index(),
    on="policyholder_id", how="inner"
)

target = "annual_premium"
y = merged[target].fillna(0)

# Model C uses v3 (dynamic feature)
X_v3 = merged[base_features + ["risk_score_v3"]].fillna(0)
X_train_v3, X_test_v3, y_train_c, y_test_c = train_test_split(X_v3, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="pricing_model_C_v3_dynamic"):
    model_c = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model_c.fit(X_train_v3, y_train_c)
    rmse_c = np.sqrt(np.mean((model_c.predict(X_test_v3) - y_test_c) ** 2))
    mlflow.log_metric("rmse", rmse_c)
    mlflow.log_param("risk_score_version", "v3_dynamic")
    print(f"Model C (risk_score_v3 dynamic): RMSE = {rmse_c:,.0f} NOK")

# Compare all three
print(f"\n{'Model':<12} {'Risk Score':<20} {'RMSE (NOK)':<15} {'Type'}")
print("-" * 60)
print(f"{'Model A':<12} {'risk_score_v1':<20} {rmse_a:>10,.0f}      Precomputed")
print(f"{'Model B':<12} {'risk_score_v2':<20} {rmse_b:>10,.0f}      Precomputed")
print(f"{'Model C':<12} {'risk_score_v3':<20} {rmse_c:>10,.0f}      Dynamic (UDF)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Key takeaway:** Three models, three feature versions, all coexist.
# MAGIC - **v1 & v2** are precomputed columns in the feature table
# MAGIC - **v3** is computed at scoring time via a Python UDF — no storage, always fresh
# MAGIC - The model doesn't know or care how the feature was computed
# MAGIC
# MAGIC In production, you'd register `compute_dynamic_risk_v3` as a **Unity Catalog function**
# MAGIC so it's governed, versioned, and reusable across teams.

# COMMAND ----------

# MAGIC %md
# MAGIC ```
# MAGIC Feature Versioning Strategies:
# MAGIC
# MAGIC ┌─────────────────────────────────────────────────────────┐
# MAGIC │  Strategy 1: Column Versioning (RECOMMENDED START)     │
# MAGIC │  ┌────────────────────────────────────────────────┐    │
# MAGIC │  │ risk_features                                  │    │
# MAGIC │  │ ├── policyholder_id (PK)                       │    │
# MAGIC │  │ ├── age, tenure, claims_count, ...             │    │
# MAGIC │  │ ├── risk_score_v1  ◄── Model A reads this     │    │
# MAGIC │  │ └── risk_score_v2  ◄── Model B reads this     │    │
# MAGIC │  └────────────────────────────────────────────────┘    │
# MAGIC │  ✓ Simple  ✓ No data duplication  ✓ One governed table │
# MAGIC ├─────────────────────────────────────────────────────────┤
# MAGIC │  Strategy 2: Table Versioning                          │
# MAGIC │  ┌──────────────────┐  ┌──────────────────┐           │
# MAGIC │  │ risk_features_v1 │  │ risk_features_v2 │           │
# MAGIC │  └──────────────────┘  └──────────────────┘           │
# MAGIC │  ✓ Clean separation  ✗ Data duplication  ✗ More tables │
# MAGIC ├─────────────────────────────────────────────────────────┤
# MAGIC │  Strategy 3: FeatureFunctions                          │
# MAGIC │  ┌────────────────────────────────────────────────┐    │
# MAGIC │  │ compute_risk_v3(claim_count, recency, credit)  │    │
# MAGIC │  │ → Computed at serving time                     │    │
# MAGIC │  └────────────────────────────────────────────────┘    │
# MAGIC │  ✓ Dynamic  ✓ Real-time inputs  ✗ More complex        │
# MAGIC └─────────────────────────────────────────────────────────┘
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary: Your Q4 Answered
# MAGIC
# MAGIC | Strategy | When to Use | Pros | Cons |
# MAGIC |----------|-------------|------|------|
# MAGIC | **Column versioning** | Most cases (start here) | Simple, single table, no duplication | Table grows wider over time |
# MAGIC | **Table versioning** | Major schema changes | Clean separation | Data duplication, more governance overhead |
# MAGIC | **FeatureFunctions** | Dynamic/real-time features | Request-time computation | More complex to test and debug |
# MAGIC
# MAGIC **Recommendation:** Start with column versioning.
# MAGIC - Add `risk_score_v2` alongside `risk_score_v1`
# MAGIC - Existing models keep reading v1 — zero disruption
# MAGIC - New models use v2
# MAGIC - UC lineage tracks which models depend on which columns
# MAGIC - When you retire Model A → drop the v1 column
