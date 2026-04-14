# Databricks notebook source
# MAGIC %md
# MAGIC # AI Parse Document: Extract Structured Data from Insurance Claim PDFs
# MAGIC Turn unstructured claim documents into queryable data — no OCR pipeline, no ML model, one SQL function.

# COMMAND ----------

# MAGIC %md
# MAGIC ## The Problem
# MAGIC Insurance companies receive thousands of claim documents in PDF format — adjuster reports, medical records, police reports.
# MAGIC Today: manual reading, copy-paste into systems, weeks of processing.
# MAGIC With `ai_parse_document`: automated extraction, structured output, instant processing.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview: Claim Documents in Our Volume

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM LIST('/Volumes/${catalog}/fremtind/claim_documents/')

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Parse a Single Claim Document
# MAGIC `ai_parse_document` reads the binary PDF and extracts every structural element: titles, tables, text blocks.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   path,
# MAGIC   ai_parse_document(content, map('version', '2.0')) AS parsed
# MAGIC FROM read_files(
# MAGIC   '/Volumes/${catalog}/fremtind/claim_documents/claim_CLM_2025_00512.pdf',
# MAGIC   format => 'binaryFile'
# MAGIC )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Parse ALL Claim Documents at Once
# MAGIC Point it at the entire volume — every PDF gets parsed in parallel.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE ${catalog}.${schema}.parsed_claims AS
# MAGIC SELECT
# MAGIC   path,
# MAGIC   ai_parse_document(content, map('version', '2.0')) AS parsed
# MAGIC FROM read_files(
# MAGIC   '/Volumes/${catalog}/fremtind/claim_documents/',
# MAGIC   format => 'binaryFile'
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT path, parsed:document:elements[1]:content as title, parsed:document:elements[3]:content as details
# MAGIC FROM ${catalog}.${schema}.parsed_claims

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Combine with AI Functions — Extract Structured Fields
# MAGIC Now take the parsed text and use `ai_extract` to pull out specific claim fields.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   path,
# MAGIC   ai_extract(
# MAGIC     parsed:document:elements[3]:content,
# MAGIC     ARRAY('claim_reference', 'claim_type', 'policyholder_name')
# MAGIC   ) as claim_metadata
# MAGIC FROM ${catalog}.${schema}.parsed_claims

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Full Pipeline — Parse → Extract → Classify → Score
# MAGIC Chain the AI functions: parse the PDF, extract text, classify the claim type, and score for fraud.

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH parsed AS (
# MAGIC   SELECT
# MAGIC     path,
# MAGIC     parsed:document AS doc,
# MAGIC     -- Concatenate all text elements into a single string
# MAGIC     ARRAY_JOIN(
# MAGIC       TRANSFORM(
# MAGIC         FILTER(parsed:document:elements, x -> x:type IN ('text', 'title')),
# MAGIC         x -> x:content
# MAGIC       ), ' '
# MAGIC     ) AS full_text
# MAGIC   FROM ${catalog}.${schema}.parsed_claims
# MAGIC )
# MAGIC SELECT
# MAGIC   REGEXP_EXTRACT(path, '([^/]+)$') as filename,
# MAGIC   ai_classify(full_text, ARRAY('water_damage', 'collision', 'theft', 'fire', 'travel_medical', 'fraud_suspected')) as claim_type,
# MAGIC   ai_extract(full_text, ARRAY('claim_reference', 'policyholder_name', 'amount_claimed', 'status')) as extracted_fields,
# MAGIC   LEFT(full_text, 200) as text_preview
# MAGIC FROM parsed

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC | Step | Function | What It Does |
# MAGIC |------|----------|-------------|
# MAGIC | Parse | `ai_parse_document()` | PDF binary → structured elements (title, text, tables) |
# MAGIC | Extract | `ai_extract()` | Free text → specific fields (claim ref, amount, status) |
# MAGIC | Classify | `ai_classify()` | Categorize claim type from content |
# MAGIC | Score | `ai_query()` | Custom analysis (fraud scoring, summarization) |
# MAGIC
# MAGIC **One volume of PDFs → one SQL pipeline → structured, queryable, governed data.**
# MAGIC No OCR service. No ML model. No Python. Full Unity Catalog governance.
