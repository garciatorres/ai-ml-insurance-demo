# AI & ML on Databricks — Insurance Demo Kit

A complete, ready-to-run demo showcasing Databricks AI/ML capabilities using synthetic Norwegian insurance data. Built for hands-on customer sessions.

## What's Inside

| Notebook | Topic | Duration |
|----------|-------|----------|
| `00_setup_data` | Generate 3,300 rows of synthetic insurance data (policyholders, policies, claims, premiums, feedback, risk features) | Run once |
| `01_ai_functions_insurance` | AI Functions: classify claims, extract entities, generate summaries, score fraud risk — all in SQL | 10 min |
| `02_model_serving_deepdive` | Model Serving: create endpoints, A/B traffic routing, multi-model with different features, governance & observability | 15 min |
| `03_hybrid_mlops` | Hybrid MLOps: train in Databricks, export to UC Volume, load with vanilla MLflow — no Databricks dependency | 10 min |
| `04_feature_engineering` | Feature Engineering: Lakebase direct connection vs Feature Serving Endpoints | 10 min |
| `05_feature_versioning` | Feature Versioning: column-based versioning, FeatureFunctions as UDFs, three models coexisting | 10 min |
| `06_ai_parse_document` | Document AI: parse insurance claim PDFs, extract structured data, chain with AI Functions | 10 min |

## Quick Start

### Prerequisites

- A Databricks workspace (AWS or Azure)
- A SQL Warehouse (serverless recommended)
- Databricks CLI installed locally (`pip install databricks-cli`)
- Unity Catalog enabled with a catalog you can write to

### Step 1: Create your catalog and schema

```sql
CREATE CATALOG IF NOT EXISTS <your_catalog>;
CREATE SCHEMA IF NOT EXISTS <your_catalog>.<your_schema>;
```

### Step 2: Generate the demo data

```bash
# Authenticate
databricks auth login --profile <your_profile>

# Find your warehouse ID
databricks warehouses list

# Generate data (takes ~30 seconds)
python data/generate_data.py \
  --profile <your_profile> \
  --warehouse-id <your_warehouse_id> \
  --catalog <your_catalog> \
  --schema <your_schema>
```

### Step 3: Upload notebooks

```bash
databricks workspace mkdirs /Workspace/Users/<your_email>/ai-ml-insurance-demo

for nb in notebooks/*.py; do
  name=$(basename "$nb" .py)
  databricks workspace import \
    "/Workspace/Users/<your_email>/ai-ml-insurance-demo/$name" \
    --file "$nb" --language PYTHON --format SOURCE --overwrite \
    --profile <your_profile>
done
```

### Step 4: Upload claim PDFs (for notebook 06)

```bash
# Create a volume for the PDFs
databricks api post /api/2.0/sql/statements --json '{
  "statement": "CREATE VOLUME IF NOT EXISTS <your_catalog>.<your_schema>.claim_documents",
  "warehouse_id": "<your_warehouse_id>"
}' --profile <your_profile>

# Upload PDFs
for pdf in pdfs/*.pdf; do
  databricks fs cp "$pdf" \
    "dbfs:/Volumes/<your_catalog>/<your_schema>/claim_documents/$(basename $pdf)" \
    --overwrite --profile <your_profile>
done
```

### Step 5: Configure notebooks

When you open each notebook, set the **catalog** and **schema** widgets at the top to match your environment.

For SQL-only notebooks (01, 06): the widgets are SQL widgets — set them in the first code cell.
For Python notebooks (02-05): the widgets use `dbutils.widgets`.

### Step 6: Run!

Run the notebooks in order:
1. `00_setup_data` — creates all tables (run once)
2. `01_ai_functions_insurance` — AI Functions demo (no dependencies)
3. `02_model_serving_deepdive` — trains models, creates serving endpoint (~15 min for endpoint provisioning)
4. `03_hybrid_mlops` — exports model to Volume
5. `04_feature_engineering` — feature table + Lakebase comparison
6. `05_feature_versioning` — column versioning + FeatureFunctions
7. `06_ai_parse_document` — PDF parsing pipeline

## Optional: Genie Space

Create a Genie Space connected to the claims, policies, premiums, and policyholders tables for a natural language analytics demo. Add these instructions to the Genie Space:

```
You are a data analytics assistant for an insurance company.

Domain terminology:
- Loss ratio = total claims paid / total premiums earned (as percentage)
- Frequency = number of claims / number of policies
- Severity = average claim amount
- Deductible = amount policyholder pays before insurance kicks in
- Premium = amount charged for coverage

Policy types: home, motor, travel, liability, accident.

When calculating loss ratio, use amount_paid from claims and premium_amount from premiums.
County information is on both policyholders and claims tables.
```

## Optional: Lakebase

If your workspace has Lakebase enabled, you can create a Lakebase instance and sync the risk_features table for millisecond-latency feature serving:

```bash
# Create instance
databricks api post /api/2.0/database/instances --json '{
  "name": "insurance-features",
  "capacity": "CU_1"
}' --profile <your_profile>

# Register UC catalog (via UI: Catalog Explorer > Create Catalog > Database Catalog)
# Then create and populate table:
# CREATE TABLE <lakebase_catalog>.<schema>.risk_features (...);
# INSERT INTO <lakebase_catalog>.<schema>.risk_features SELECT * FROM <catalog>.<schema>.risk_features;
```

Notebook 04 includes live Lakebase queries when a Lakebase catalog is available.

## Data Overview

| Table | Rows | Key Fields |
|-------|------|------------|
| policyholders | 300 | Norwegian names, 11 counties, risk segments |
| policies | 500 | 5 product types (home, motor, travel, liability, accident) |
| claims | 800 | 40+ free-text description templates, ~5% fraud-flagged |
| premiums | 1,200 | Quarterly payments linked to policies |
| customer_feedback | 200 | Positive/negative/neutral sentiment mix |
| risk_features | 300 | Precomputed risk scores, one per policyholder |

The claims table has rich free-text descriptions designed for AI Functions demos — water damage, collisions, theft, fire, travel medical emergencies, and fraud cases with subtle red flags.

5 PDF claim documents are included for the `ai_parse_document` demo, including a suspected fraud case with SIU referral notes.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `%pip install` hangs | Split pip install and `restartPython()` into separate cells |
| `ai_classify` / `ai_query` slow | Reduce `LIMIT` to 5 for live demos. Foundation model endpoints need warm-up. |
| Serving endpoint creation takes too long | `create_and_wait` can take 10-15 min. Pre-create before the demo. |
| `Decimal` type errors in pandas | Add `pd.to_numeric(df[col], errors="coerce")` on decimal columns |
| Online Tables not available | Use Lakebase Synced Tables instead (see Optional section above) |
| Anything else | Use **Genie Code** to diagnose and fix it :) |

## Credits

Built by Douglas Garcia (Databricks Solutions Architect) with assistance from Claude Code.
