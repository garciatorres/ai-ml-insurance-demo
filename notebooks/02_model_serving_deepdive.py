# Databricks notebook source
# MAGIC %md
# MAGIC # Model Serving Deep Dive
# MAGIC **Your question:** How configurable are endpoints? Multiple models on one endpoint? Traffic routing?
# MAGIC
# MAGIC **Answer:** Fully configurable. Let me show you.

# COMMAND ----------

# MAGIC %pip install databricks-sdk mlflow xgboost scikit-learn --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from pyspark.sql import SparkSession
import pandas as pd
import numpy as np

mlflow.set_registry_uri("databricks-uc")
spark = SparkSession.builder.getOrCreate()

CATALOG = dbutils.widgets.get("catalog") if "dbutils" in dir() else "main"
SCHEMA = dbutils.widgets.get("schema") if "dbutils" in dir() else "insurance"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.claim_severity_model"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Train a Claim Severity Model
# MAGIC Quick XGBoost model on risk features — gives us something concrete to deploy.

# COMMAND ----------

# Load risk features
df = spark.table(f"{CATALOG}.{SCHEMA}.risk_features").toPandas()

# Cast decimal columns to float to avoid type issues
for col in df.select_dtypes(include=['object']).columns:
    df[col] = pd.to_numeric(df[col], errors='ignore')
for col in ['total_claims_amount', 'avg_claim_amount']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

features = ["age", "tenure_years", "total_claims_count", "months_since_last_claim",
            "policy_count", "credit_score", "vehicle_age_years"]
target = "avg_claim_amount"

X = df[features].fillna(0)
y = df[target].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train v1
with mlflow.start_run(run_name="claim_severity_v1") as run:
    model_v1 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model_v1.fit(X_train, y_train)

    preds = model_v1.predict(X_test)
    rmse = np.sqrt(np.mean((preds - y_test) ** 2))
    mlflow.log_metric("rmse", rmse)
    mlflow.log_param("model_type", "xgboost")
    mlflow.log_param("version", "v1")

    signature = infer_signature(X_train, model_v1.predict(X_train))
    mlflow.sklearn.log_model(model_v1, "model", signature=signature,
                             registered_model_name=MODEL_NAME)
    print(f"Model v1 registered. RMSE: {rmse:.2f}")

# COMMAND ----------

# Train v2 (different hyperparameters — the challenger)
with mlflow.start_run(run_name="claim_severity_v2") as run:
    model_v2 = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
    model_v2.fit(X_train, y_train)

    preds = model_v2.predict(X_test)
    rmse = np.sqrt(np.mean((preds - y_test) ** 2))
    mlflow.log_metric("rmse", rmse)
    mlflow.log_param("model_type", "xgboost")
    mlflow.log_param("version", "v2")

    signature = infer_signature(X_train, model_v2.predict(X_train))
    mlflow.sklearn.log_model(model_v2, "model", signature=signature,
                             registered_model_name=MODEL_NAME)
    print(f"Model v2 registered. RMSE: {rmse:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Create a Serving Endpoint
# MAGIC One API call. Serverless, auto-scaling, pay per request.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput, ServedEntityInput, TrafficConfig, Route
)

w = WorkspaceClient()

# Get latest model versions
from mlflow import MlflowClient
client = MlflowClient()
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
versions_sorted = sorted(versions, key=lambda v: int(v.version))
v1_version = versions_sorted[-2].version if len(versions_sorted) >= 2 else versions_sorted[0].version
v2_version = versions_sorted[-1].version

print(f"Model v1: version {v1_version}")
print(f"Model v2: version {v2_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Endpoint Configuration
# MAGIC Notice the options: compute size, scale-to-zero, environment variables.

# COMMAND ----------

ENDPOINT_NAME = "fremtind-claim-severity"

try:
    endpoint = w.serving_endpoints.create_and_wait(
        name=ENDPOINT_NAME,
        config=EndpointCoreConfigInput(
            served_entities=[
                ServedEntityInput(
                    entity_name=MODEL_NAME,
                    entity_version=v1_version,
                    name="claim-severity-v1",
                    workload_size="Small",
                    scale_to_zero_enabled=True,
                )
            ]
        )
    )
    print(f"Endpoint '{ENDPOINT_NAME}' created successfully")
except Exception as e:
    if "already exists" in str(e).lower():
        print(f"Endpoint '{ENDPOINT_NAME}' already exists — will update config")
    else:
        raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: A/B Traffic Split — Multiple Models, One Endpoint
# MAGIC Same endpoint, two model versions. 80/20 traffic split for controlled rollout.

# COMMAND ----------

w.serving_endpoints.update_config_and_wait(
    name=ENDPOINT_NAME,
    served_entities=[
        ServedEntityInput(
            entity_name=MODEL_NAME,
            entity_version=v1_version,
            name="claim-severity-v1",
            workload_size="Small",
            scale_to_zero_enabled=True,
        ),
        ServedEntityInput(
            entity_name=MODEL_NAME,
            entity_version=v2_version,
            name="claim-severity-v2",
            workload_size="Small",
            scale_to_zero_enabled=True,
        ),
    ],
    traffic_config=TrafficConfig(
        routes=[
            Route(served_model_name="claim-severity-v1", traffic_percentage=80),
            Route(served_model_name="claim-severity-v2", traffic_percentage=20),
        ]
    )
)
print("Updated: 80% → v1, 20% → v2")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3b: Different Models, Different Features — Same Endpoint
# MAGIC This answers Øyvind's question directly: each route can serve a **completely different model**
# MAGIC with a **completely different input schema**. One endpoint, two independent models.

# COMMAND ----------

# Train a DIFFERENT model with DIFFERENT features — a fraud risk model
fraud_features = ["total_claims_count", "avg_claim_amount", "months_since_last_claim", "credit_score"]
FRAUD_MODEL_NAME = f"{CATALOG}.{SCHEMA}.fraud_risk_model"

df_fraud = spark.table(f"{CATALOG}.{SCHEMA}.risk_features").toPandas()
X_fraud = df_fraud[fraud_features].fillna(0)
# Cast avg_claim_amount from Decimal to float
X_fraud["avg_claim_amount"] = pd.to_numeric(X_fraud["avg_claim_amount"], errors="coerce").fillna(0)
# Binary target: high risk if risk_score_v1 > 0.5
y_fraud = (pd.to_numeric(df_fraud["risk_score_v1"], errors="coerce").fillna(0) > 0.5).astype(int)

from xgboost import XGBClassifier

with mlflow.start_run(run_name="fraud_risk_classifier"):
    fraud_model = XGBClassifier(n_estimators=80, max_depth=3, random_state=42)
    fraud_model.fit(X_fraud, y_fraud)

    signature = infer_signature(X_fraud, fraud_model.predict(X_fraud))
    mlflow.sklearn.log_model(fraud_model, "model", signature=signature,
                             registered_model_name=FRAUD_MODEL_NAME)
    print(f"Fraud model registered: {FRAUD_MODEL_NAME}")
    print(f"Features: {fraud_features} (4 features — DIFFERENT from claim severity's 7)")

# COMMAND ----------

# Get fraud model version and deploy both models on the same endpoint
fraud_versions = client.search_model_versions(f"name='{FRAUD_MODEL_NAME}'")
fraud_version = max(fraud_versions, key=lambda v: int(v.version)).version

# Both models get 50/50 traffic — the key is both must be >0% to be provisioned
# When querying with served-model-name header, the request goes directly to that model
w.serving_endpoints.update_config_and_wait(
    name=ENDPOINT_NAME,
    served_entities=[
        ServedEntityInput(
            entity_name=MODEL_NAME,
            entity_version=v1_version,
            name="claim-severity",
            workload_size="Small",
            scale_to_zero_enabled=True,
        ),
        ServedEntityInput(
            entity_name=FRAUD_MODEL_NAME,
            entity_version=fraud_version,
            name="fraud-risk",
            workload_size="Small",
            scale_to_zero_enabled=True,
        ),
    ],
    traffic_config=TrafficConfig(
        routes=[
            Route(served_model_name="claim-severity", traffic_percentage=50),
            Route(served_model_name="fraud-risk", traffic_percentage=50),
        ]
    )
)
print("Two DIFFERENT models on one endpoint:")
print("  claim-severity: 7 features (age, tenure, claims, recency, policies, credit, vehicle_age)")
print("  fraud-risk:     4 features (claims_count, avg_amount, recency, credit)")
print("  → Same URL, client routes via 'served-model-name' header")

# COMMAND ----------

# Query each model by name using REST API with proper auth
import requests

# Get token that works on serverless
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().getOrElse(None)
if not token:
    token = w._config._header_factory()["Authorization"].split(" ")[1]

endpoint_url = f"{w.config.host}/serving-endpoints/{ENDPOINT_NAME}/invocations"
auth_headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

print("=== Query claim-severity model (7 features) ===")
resp1 = requests.post(endpoint_url,
    json={"dataframe_records": [{"age": 42, "tenure_years": 8, "total_claims_count": 3,
           "months_since_last_claim": 6, "policy_count": 2, "credit_score": 720, "vehicle_age_years": 4}]},
    headers={**auth_headers, "served-model-name": "claim-severity"})
print(f"Predicted severity: {resp1.json()}")

print("\n=== Query fraud-risk model (4 features) ===")
resp2 = requests.post(endpoint_url,
    json={"dataframe_records": [{"total_claims_count": 5, "avg_claim_amount": 180000.0,
           "months_since_last_claim": 2, "credit_score": 480}]},
    headers={**auth_headers, "served-model-name": "fraud-risk"})
print(f"Predicted fraud risk: {resp2.json()}")

print("\nSame endpoint URL. Different models. Different features.")
print("Client specifies which model via 'served-model-name' header.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Query the Endpoint (SDK)
# MAGIC The SDK `query()` works when all models share the same schema (like the A/B split in Step 3).

# COMMAND ----------

# Query using SDK — this goes to whichever model the traffic config routes to
sample = X_test.head(5).to_dict(orient="records")
print("Input features:")
for s in sample:
    print(f"  Age: {s['age']}, Tenure: {s['tenure_years']}y, Claims: {s['total_claims_count']}, Credit: {s['credit_score']}")

response = w.serving_endpoints.query(
    name=ENDPOINT_NAME,
    dataframe_records=sample
)

print(f"\nPredictions: {response.predictions}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Custom Environment (Dependencies)
# MAGIC If your model needs specific packages — actuarial libraries, specific sklearn version — define them.

# COMMAND ----------

# Show current endpoint configuration
endpoint = w.serving_endpoints.get(name=ENDPOINT_NAME)
for entity in endpoint.config.served_entities:
    print(f"Model: {entity.name}")
    print(f"  Entity: {entity.entity_name} v{entity.entity_version}")
    print(f"  Workload: {entity.workload_size}")
    print(f"  Scale-to-zero: {entity.scale_to_zero_enabled}")
    print()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Limitations — Transparency Matters
# MAGIC
# MAGIC | Limit | Value | Impact for Fremtind |
# MAGIC |-------|-------|---------------------|
# MAGIC | Max payload | 16 MB | Fine for feature vectors |
# MAGIC | Request timeout | 5 min (std) / 2 hr (long) | Fine for real-time pricing |
# MAGIC | GPU (custom models) | Provisioned throughput only | Use for foundation models |
# MAGIC | Max endpoints | 1000 per workspace | No concern |
# MAGIC
# MAGIC **For batch scoring millions of policies → use batch inference on a cluster instead.**

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Governance & Observability — Live in the UI
# MAGIC **→ Switch to the Databricks UI now**
# MAGIC
# MAGIC Open the endpoint: **Serving → fremtind-claim-severity**
# MAGIC
# MAGIC Show these tabs:
# MAGIC 1. **Permissions** — per-user/group access control
# MAGIC 2. **AI Gateway** — rate limits, payload logging toggle
# MAGIC 3. **Metrics** — live latency, QPS, error rates from the queries we just ran

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Serving observability via system tables — cost and usage tracking
# MAGIC SELECT
# MAGIC   endpoint_name,
# MAGIC   served_entity_name,
# MAGIC   COUNT(*) as total_requests,
# MAGIC   ROUND(AVG(request_processing_time_ms), 1) as avg_latency_ms,
# MAGIC   DATE_TRUNC('hour', request_time) as hour
# MAGIC FROM system.serving.served_entity_invocations
# MAGIC WHERE endpoint_name LIKE '%fremtind%'
# MAGIC   AND request_time > CURRENT_DATE() - INTERVAL 1 DAY
# MAGIC GROUP BY endpoint_name, served_entity_name, DATE_TRUNC('hour', request_time)
# MAGIC ORDER BY hour DESC

# COMMAND ----------

# MAGIC %md
# MAGIC **What you just saw:**
# MAGIC - **Governance**: who can access the endpoint, rate limits per user, every request logged
# MAGIC - **Observability**: latency, throughput, errors — live metrics + system tables for cost tracking
# MAGIC - **No extra setup** — this comes out of the box with every serving endpoint

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary: Your Q1 Answered
# MAGIC
# MAGIC - **Endpoints are fully configurable**: compute size, scaling, environment, auto-scaling
# MAGIC - **Multiple models per endpoint**: each with independent scaling
# MAGIC - **Traffic splitting**: A/B testing, canary deployments, controlled rollout
# MAGIC - **Named routing**: different models, different features, same URL — client picks via header
# MAGIC - **Governance + observability**: permissions, rate limits, payload logging, system tables — out of the box
