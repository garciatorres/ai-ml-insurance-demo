# Databricks notebook source
# MAGIC %md
# MAGIC # AI Functions: LLMs Meet Your Insurance Data
# MAGIC Extract value from unstructured claims text using SQL — no model training, no deployment.
# MAGIC
# MAGIC **What you'll see:**
# MAGIC - `ai_classify()` — Categorize claims by type
# MAGIC - `ai_extract()` — Pull structured data from free text
# MAGIC - `ai_generate()` — Summarize claims
# MAGIC - `ai_query()` — Fraud risk scoring with reasoning
# MAGIC - Sentiment analysis on customer feedback

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Set your catalog and schema here
# MAGIC CREATE WIDGET TEXT catalog DEFAULT 'main';
# MAGIC CREATE WIDGET TEXT schema DEFAULT 'insurance';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview: Claims Data
# MAGIC Each claim has a free-text `description` written by adjusters. Today this text sits unused — let's change that.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT claim_id, claim_type, description, amount_claimed, status
# MAGIC FROM ${catalog}.${schema}.claims
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Classify Claims by Type
# MAGIC One SQL function. No model to train. The LLM reads each description and assigns the category.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   claim_id,
# MAGIC   claim_type as actual_type,
# MAGIC   ai_classify(
# MAGIC     description,
# MAGIC     ARRAY('water_damage', 'collision', 'theft', 'fire', 'personal_injury', 'weather_damage', 'vandalism', 'glass_damage', 'liability', 'travel_medical')
# MAGIC   ) as predicted_type,
# MAGIC   LEFT(description, 80) as description_preview
# MAGIC FROM ${catalog}.${schema}.claims
# MAGIC WHERE description IS NOT NULL
# MAGIC LIMIT 20

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Extract Structured Data from Free Text
# MAGIC Turn free-text descriptions into queryable columns: damage type, estimated amount, location, injured party.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   claim_id,
# MAGIC   ai_extract(
# MAGIC     description,
# MAGIC     ARRAY('damage_type', 'estimated_amount_nok', 'location', 'injured_party', 'root_cause')
# MAGIC   ) as extracted_entities,
# MAGIC   LEFT(description, 100) as description_preview
# MAGIC FROM ${catalog}.${schema}.claims
# MAGIC WHERE description IS NOT NULL
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Generate Claim Summaries
# MAGIC Long adjuster descriptions → one-line summaries for dashboards and management reports.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   claim_id,
# MAGIC   ai_generate(
# MAGIC     CONCAT('Summarize this insurance claim in one concise sentence: ', description)
# MAGIC   ) as summary,
# MAGIC   amount_claimed,
# MAGIC   status
# MAGIC FROM ${catalog}.${schema}.claims
# MAGIC WHERE description IS NOT NULL
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Fraud Risk Scoring with Reasoning
# MAGIC Ask the LLM to analyze each claim against common fraud indicators.
# MAGIC This gives your fraud team a **prioritized queue** — not a replacement.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   claim_id,
# MAGIC   amount_claimed,
# MAGIC   ai_query(
# MAGIC     'databricks-meta-llama-3-3-70b-instruct',
# MAGIC     CONCAT(
# MAGIC       'You are an insurance fraud analyst. Analyze this claim description for fraud indicators ',
# MAGIC       '(inconsistent timeline, exaggerated damages, vague details, missing evidence, suspicious circumstances). ',
# MAGIC       'Return a JSON object with two fields: "fraud_risk_score" (integer 1-10, where 10 is highest risk) ',
# MAGIC       'and "reasoning" (brief explanation). Claim description: ', description
# MAGIC     )
# MAGIC   ) as fraud_analysis,
# MAGIC   fraud_flag as actual_fraud
# MAGIC FROM ${catalog}.${schema}.claims
# MAGIC WHERE description IS NOT NULL
# MAGIC LIMIT 15

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Sentiment Analysis on Customer Feedback
# MAGIC Same approach for customer communications — complaint emails, call transcripts, app reviews.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   feedback_id,
# MAGIC   channel,
# MAGIC   ai_classify(
# MAGIC     feedback_text,
# MAGIC     ARRAY('positive', 'negative', 'neutral')
# MAGIC   ) as sentiment,
# MAGIC   feedback_text
# MAGIC FROM ${catalog}.${schema}.customer_feedback
# MAGIC LIMIT 15

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC | Task | Function | Model Required? | Governance |
# MAGIC |------|----------|----------------|------------|
# MAGIC | Classification | `ai_classify()` | No | Full UC |
# MAGIC | Entity extraction | `ai_extract()` | No | Full UC |
# MAGIC | Text generation | `ai_generate()` | No | Full UC |
# MAGIC | Custom prompts | `ai_query()` | No | Full UC |
# MAGIC
# MAGIC All of this runs on your **SQL warehouse**. No Python, no model deployment.
# MAGIC The LLM never sees data outside your workspace boundary.
