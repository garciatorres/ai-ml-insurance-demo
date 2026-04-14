# Databricks notebook source
# MAGIC %md
# MAGIC # Hybrid MLOps: Train in Databricks, Serve Anywhere
# MAGIC **Your question:** Can we train models here and serve them externally? How does the Model Registry fit?
# MAGIC
# MAGIC **Answer:** Yes. Train → Register in UC → Export MLflow artifact → Serve on any infrastructure.

# COMMAND ----------

# MAGIC %pip install databricks-sdk mlflow xgboost scikit-learn --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import pandas as pd
import numpy as np
import os
import json

mlflow.set_registry_uri("databricks-uc")

CATALOG = dbutils.widgets.get("catalog") if "dbutils" in dir() else "main"
SCHEMA = dbutils.widgets.get("schema") if "dbutils" in dir() else "insurance"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.pricing_model"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Train a Pricing Model with MLflow Tracking
# MAGIC MLflow logs everything: parameters, metrics, model artifact, training data signature.
# MAGIC This is your **reproducibility layer**.

# COMMAND ----------

# Load and prepare data
df = spark.table(f"{CATALOG}.{SCHEMA}.risk_features").toPandas()
policies = spark.table(f"{CATALOG}.{SCHEMA}.policies").toPandas()

# Merge to get annual_premium as target
merged = df.merge(
    policies.groupby("policyholder_id").agg({"annual_premium": "mean"}).reset_index(),
    on="policyholder_id", how="inner"
)

features = ["age", "tenure_years", "total_claims_count", "avg_claim_amount",
            "months_since_last_claim", "policy_count", "credit_score",
            "vehicle_age_years", "risk_score_v1"]
target = "annual_premium"

X = merged[features].fillna(0)
y = merged[target].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="pricing_model_production") as run:
    model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = np.sqrt(np.mean((preds - y_test) ** 2))
    mae = np.mean(np.abs(preds - y_test))

    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_param("model_type", "xgboost")
    mlflow.log_param("use_case", "insurance_pricing")
    mlflow.log_param("n_features", len(features))

    signature = infer_signature(X_train, model.predict(X_train))
    model_info = mlflow.sklearn.log_model(
        model, "model",
        signature=signature,
        registered_model_name=MODEL_NAME
    )
    print(f"Model registered: {MODEL_NAME}")
    print(f"RMSE: {rmse:.2f} NOK | MAE: {mae:.2f} NOK")
    print(f"Run ID: {run.info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Register in Unity Catalog
# MAGIC Governance: who created it, what data trained it, approval workflows, lineage.

# COMMAND ----------

client = MlflowClient()

# Set production alias
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
latest = max(versions, key=lambda v: int(v.version))
client.set_registered_model_alias(MODEL_NAME, "production", latest.version)

print(f"Model: {MODEL_NAME}")
print(f"Version: {latest.version}")
print(f"Alias: 'production'")
print(f"Source: {latest.source}")
print(f"Status: {latest.status}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Export Model Artifact to Cloud Storage
# MAGIC Export the MLflow model to a UC Volume — portable, persistent, accessible from any external system.
# MAGIC The artifact contains: `MLmodel`, `model.pkl`, `conda.yaml`, `requirements.txt`.

# COMMAND ----------

# Download artifact to driver (temp), then copy to a UC Volume for persistent cloud storage
model_uri = f"models:/{MODEL_NAME}@production"
local_path = mlflow.artifacts.download_artifacts(model_uri, dst_path="/tmp/fremtind_pricing_model")

# Copy to UC Volume — this is S3/ADLS under the hood, accessible from anywhere
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/claim_documents/exported_models/pricing_model"
dbutils.fs.mkdirs(VOLUME_PATH)
dbutils.fs.cp(f"file://{local_path}", VOLUME_PATH, recurse=True)

print(f"Model exported to: {VOLUME_PATH}")
print(f"\nFiles in model artifact:")
for f in dbutils.fs.ls(VOLUME_PATH):
    print(f"  {f.name:30s} ({f.size:,} bytes)")

# COMMAND ----------

# MAGIC %md
# MAGIC The model is now in cloud storage (S3/ADLS via the UC Volume).
# MAGIC Your CI/CD pipeline, Kubernetes pod, or SageMaker endpoint can pull it directly.

# COMMAND ----------

# Show the MLmodel file — this is the contract between training and serving
mlmodel_content = dbutils.fs.head(f"{VOLUME_PATH}/MLmodel", 2000)
print(mlmodel_content)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Load with Vanilla MLflow — No Databricks Dependency
# MAGIC Pure open-source MLflow. Your serving infrastructure loads and serves this model.
# MAGIC This simulates what runs on your K8s cluster, SageMaker, or bare VM.

# COMMAND ----------

# Load from the local copy (simulates your external infra loading the artifact)
loaded_model = mlflow.pyfunc.load_model(local_path)

# Run inference — works identically to how it would on K8s, SageMaker, or a bare VM
sample_input = X_test.head(5)
predictions = loaded_model.predict(sample_input)

print("Predictions (estimated annual premium in NOK):")
for i, (pred, actual) in enumerate(zip(predictions, y_test.head(5))):
    print(f"  Policyholder {i+1}: Predicted {pred:,.0f} NOK | Actual {actual:,.0f} NOK")
print(f"\nModel loaded from local path — no Databricks SDK needed at runtime.")
print(f"In production, your CI/CD pulls from: {VOLUME_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Feature Serving for External Models
# MAGIC Your external model needs fresh features? Don't duplicate feature engineering.
# MAGIC Feature Serving Endpoints bridge the gap.

# COMMAND ----------

# MAGIC %md
# MAGIC ```
# MAGIC External Architecture:
# MAGIC
# MAGIC   Your Infrastructure                    Databricks
# MAGIC   ┌──────────────┐                ┌──────────────────────┐
# MAGIC   │ Pricing API  │ ──HTTP GET──►  │ Feature Serving EP   │
# MAGIC   │ (K8s/VM)     │ ◄──features──  │ (managed REST)       │
# MAGIC   │              │                └──────────────────────┘
# MAGIC   │ MLflow Model │                         │
# MAGIC   │ (local)      │                         │ auto-sync
# MAGIC   │              │                         │
# MAGIC   │ → predict()  │                ┌──────────────────────┐
# MAGIC   └──────────────┘                │ Feature Table (UC)   │
# MAGIC                                   └──────────────────────┘
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Registry API for CI/CD Integration
# MAGIC Your CI/CD pipeline: query the registry, download the latest production model, deploy.

# COMMAND ----------

# List all versions
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
print(f"Model: {MODEL_NAME}")
print(f"Total versions: {len(versions)}\n")

for v in sorted(versions, key=lambda x: int(x.version)):
    aliases = v.aliases if v.aliases else []
    alias_str = f" [{', '.join(aliases)}]" if aliases else ""
    print(f"  Version {v.version}{alias_str}")
    print(f"    Status: {v.status}")
    print(f"    Source: {v.source}")
    print(f"    Created: {v.creation_timestamp}")
    print()

# CI/CD example: get production model URI programmatically
prod_version = client.get_model_version_by_alias(MODEL_NAME, "production")
prod_uri = f"models:/{MODEL_NAME}@production"
print(f"CI/CD would download: {prod_uri}")
print(f"Version: {prod_version.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary: Your Q2 Answered
# MAGIC
# MAGIC | Step | Where | What |
# MAGIC |------|-------|------|
# MAGIC | **Train** | Databricks | Compute + MLflow tracking |
# MAGIC | **Register** | Unity Catalog | Governance, lineage, versioning |
# MAGIC | **Export** | `mlflow.artifacts.download_artifacts()` | Standard MLflow model format |
# MAGIC | **Deploy** | Your infrastructure | `mlflow.pyfunc.load_model()` — no Databricks dependency |
# MAGIC | **Features** | Feature Serving Endpoint | Real-time feature lookup for external models |
# MAGIC
# MAGIC **Unity Catalog remains your single source of truth.**
