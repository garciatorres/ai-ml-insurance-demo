# Databricks notebook source
# MAGIC %md
# MAGIC # Feature Engineering & External Consumption
# MAGIC **Your question:** Lakebase direct connection vs Feature Serving Endpoints — when to use which?
# MAGIC
# MAGIC **Answer:** Both work. Let me show you side-by-side.

# COMMAND ----------

# MAGIC %pip install databricks-sdk mlflow --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
from pyspark.sql import SparkSession
import time

mlflow.set_registry_uri("databricks-uc")
spark = SparkSession.builder.getOrCreate()

CATALOG = dbutils.widgets.get("catalog") if "dbutils" in dir() else "main"
SCHEMA = dbutils.widgets.get("schema") if "dbutils" in dir() else "insurance"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Our Feature Table
# MAGIC The `risk_features` table we created earlier is our curated feature set — one row per policyholder
# MAGIC with risk-related attributes. This is what a Feature Table looks like in practice.

# COMMAND ----------

df_features = spark.table(f"{CATALOG}.{SCHEMA}.risk_features")
print(f"Feature table: {df_features.count()} rows, {len(df_features.columns)} columns")
df_features.select("policyholder_id", "age", "tenure_years", "total_claims_count",
                    "risk_score_v1", "credit_score", "county").show(10)

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE ${catalog}.${schema}.risk_features

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Write Features from a Pipeline
# MAGIC Your feature engineering pipeline writes to this table. In production, this would be a
# MAGIC DLT/SDP pipeline or a scheduled job. The table is versioned, governed, lineage-tracked in UC.

# COMMAND ----------

from pyspark.sql.functions import col, current_timestamp

# Simulate a pipeline refresh — add a timestamp column
updated_features = (
    spark.table(f"{CATALOG}.{SCHEMA}.risk_features")
    .withColumn("last_updated", current_timestamp())
)

print(f"Feature table: {updated_features.count()} rows")
print(f"Columns: {updated_features.columns}")
updated_features.select("policyholder_id", "age", "risk_score_v1", "credit_score", "last_updated").show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Syncing to Lakebase (Online Tables)
# MAGIC
# MAGIC In a production workspace, you would sync this feature table to Lakebase for
# MAGIC millisecond-latency lookups:
# MAGIC
# MAGIC ```sql
# MAGIC CREATE ONLINE TABLE fremtind.pricing_features_online
# MAGIC AS SELECT * FROM fremtind.risk_features;
# MAGIC ```
# MAGIC
# MAGIC The sync is automatic: when the Delta table updates, Lakebase updates.
# MAGIC This requires Online Tables to be enabled on the workspace (GA on AWS, GA on Azure).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Path 1 — Lakebase Direct Connection
# MAGIC Standard PostgreSQL protocol. Any PG driver works. Sub-millisecond reads.
# MAGIC
# MAGIC This is what your external pricing API would look like:

# COMMAND ----------

# MAGIC %md
# MAGIC ```python
# MAGIC # Your external pricing API connects directly to Lakebase
# MAGIC import psycopg2
# MAGIC import time
# MAGIC
# MAGIC conn = psycopg2.connect(
# MAGIC     host="<lakebase-instance>.cloud.databricks.com",
# MAGIC     port=443,
# MAGIC     dbname="fremtind_features",
# MAGIC     user="token",
# MAGIC     password="<databricks-token>",
# MAGIC     sslmode="require"
# MAGIC )
# MAGIC
# MAGIC cursor = conn.cursor()
# MAGIC
# MAGIC # Lookup features for a policyholder — sub-millisecond
# MAGIC start = time.time()
# MAGIC cursor.execute(
# MAGIC     "SELECT * FROM pricing_features WHERE policyholder_id = %s",
# MAGIC     ("PH0042",)
# MAGIC )
# MAGIC features = cursor.fetchone()
# MAGIC latency = (time.time() - start) * 1000
# MAGIC
# MAGIC print(f"Features: {features}")
# MAGIC print(f"Latency: {latency:.1f}ms")  # Typically ~1ms
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC **Lakebase Direct advantages:**
# MAGIC - ~1ms latency
# MAGIC - Standard PostgreSQL protocol — any driver works
# MAGIC - Full SQL capability (joins, aggregations, filters)
# MAGIC - Your existing tooling and connection pooling works
# MAGIC - 3x quota credit

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Path 2 — Feature Serving Endpoint
# MAGIC REST API managed by Databricks. Send a primary key, get back features as JSON.
# MAGIC No database driver needed — just HTTP.

# COMMAND ----------

# MAGIC %md
# MAGIC ```python
# MAGIC # Create a Feature Serving Endpoint (one-time setup, takes ~10 min)
# MAGIC from databricks.sdk import WorkspaceClient
# MAGIC from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
# MAGIC
# MAGIC w = WorkspaceClient()
# MAGIC w.serving_endpoints.create_and_wait(
# MAGIC     name="fremtind-pricing-features",
# MAGIC     config=EndpointCoreConfigInput(
# MAGIC         served_entities=[
# MAGIC             ServedEntityInput(
# MAGIC                 entity_name="catalog.schema.pricing_features",
# MAGIC                 scale_to_zero_enabled=True,
# MAGIC                 workload_size="Small"
# MAGIC             )
# MAGIC         ]
# MAGIC     )
# MAGIC )
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC Once created, querying is a simple HTTP call:

# COMMAND ----------

# MAGIC %md
# MAGIC ```python
# MAGIC # Query the Feature Serving Endpoint — from ANY external service
# MAGIC import requests
# MAGIC
# MAGIC url = "https://<workspace>.cloud.databricks.com/serving-endpoints/fremtind-pricing-features/invocations"
# MAGIC headers = {"Authorization": "Bearer <token>", "Content-Type": "application/json"}
# MAGIC
# MAGIC response = requests.post(url, json={
# MAGIC     "dataframe_records": [
# MAGIC         {"policyholder_id": "PH0001"},
# MAGIC         {"policyholder_id": "PH0042"},
# MAGIC     ]
# MAGIC }, headers=headers)
# MAGIC
# MAGIC features = response.json()
# MAGIC print(f"Features for PH0001: {features['outputs'][0]}")
# MAGIC print(f"Latency: ~10-50ms via REST")
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Live Demo: Query Features via SQL
# MAGIC Since we can't create an Online Table on this workspace, let me show you how fast
# MAGIC feature lookups are directly from the Delta table — this is what powers both paths.

# COMMAND ----------

# Simulate feature lookup latency on Delta table
import time

# Single-row lookup by primary key
start = time.time()
result = spark.sql(f"""
    SELECT * FROM {CATALOG}.{SCHEMA}.risk_features
    WHERE policyholder_id = 'PH0042'
""").collect()
delta_latency = (time.time() - start) * 1000

print(f"Policyholder PH0042:")
for col_name, val in zip(result[0].asDict().keys(), result[0].asDict().values()):
    print(f"  {col_name}: {val}")
print(f"\nDelta table lookup: {delta_latency:.0f}ms")
print(f"Lakebase would be: ~1ms (synced Online Table)")
print(f"Feature Serving EP: ~10-50ms (managed REST API)")

# COMMAND ----------

# Batch feature lookup — what a pricing pipeline would do
start = time.time()
batch_result = spark.sql(f"""
    SELECT policyholder_id, age, tenure_years, total_claims_count,
           risk_score_v1, credit_score, county
    FROM {CATALOG}.{SCHEMA}.risk_features
    WHERE county = 'Oslo'
    ORDER BY risk_score_v1 DESC
    LIMIT 10
""")
batch_result.show()
batch_latency = (time.time() - start) * 1000
print(f"Batch lookup (10 rows, filtered): {batch_latency:.0f}ms")
print(f"Lakebase supports full SQL like this — Feature Serving EP does primary key only")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Comparison: Lakebase Direct vs Feature Serving Endpoints
# MAGIC
# MAGIC | | Lakebase Direct | Feature Serving Endpoint |
# MAGIC |---|---|---|
# MAGIC | **Latency** | ~1ms | ~10-50ms |
# MAGIC | **Protocol** | PostgreSQL (TCP) | REST/HTTP |
# MAGIC | **Driver needed** | Yes (any PG driver) | No (HTTP client) |
# MAGIC | **Scaling** | You manage connections | Managed auto-scaling |
# MAGIC | **SQL support** | Full SQL | Primary key lookup only |
# MAGIC | **Combined inference** | No (features only) | Yes (lookup + predict) |
# MAGIC | **Quota credit** | 3x | 1x |
# MAGIC | **Best for** | Latency-critical + PG infra | HTTP microservices |
# MAGIC
# MAGIC **For Fremtind:** Your pricing engine needs sub-5ms latency and you have PostgreSQL infrastructure → **Lakebase direct**.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary: Your Q3 Answered
# MAGIC
# MAGIC - **Lakebase direct** = standard PostgreSQL, ~1ms, your existing tooling works, 3x quota credit
# MAGIC - **Feature Serving Endpoint** = managed REST API, ~10-50ms, no driver needed
# MAGIC - **Both are governed** by Unity Catalog — same access controls, lineage, audit
# MAGIC - **Recommendation for Fremtind**: Lakebase direct for latency-sensitive pricing, Feature Serving for convenience endpoints
