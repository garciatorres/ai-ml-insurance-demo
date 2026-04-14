# Databricks notebook source
# MAGIC %md
# MAGIC # Fremtind Forsikring — Synthetic Insurance Data Setup
# MAGIC Creates realistic Norwegian insurance data for the AI & ML demo session.
# MAGIC **Run this notebook once before the demo to populate `${catalog}.${schema}`.**

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS ${catalog}.${schema};

# COMMAND ----------

# MAGIC %md
# MAGIC ## Policyholders (300 rows)

# COMMAND ----------

import random
import uuid
from datetime import date, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.types import *

spark = SparkSession.builder.getOrCreate()

CATALOG = dbutils.widgets.get("catalog") if "dbutils" in dir() else "main"
SCHEMA = dbutils.widgets.get("schema") if "dbutils" in dir() else "insurance"

# Norwegian names
first_names_m = ["Ola", "Erik", "Lars", "Jan", "Per", "Knut", "Bjorn", "Harald", "Magnus", "Anders",
                 "Tor", "Svein", "Geir", "Jon", "Trond", "Morten", "Rune", "Thomas", "Kristian", "Hans",
                 "Simen", "Markus", "Petter", "Henrik", "Stian", "Vegard", "Oystein", "Espen", "Hakon", "Leif"]
first_names_f = ["Kari", "Ingrid", "Anne", "Liv", "Silje", "Hilde", "Marit", "Bente", "Tone", "Astrid",
                 "Heidi", "Gro", "Randi", "Ellen", "Nina", "Camilla", "Lene", "Ida", "Mette", "Berit",
                 "Solveig", "Turid", "Kristin", "Maria", "Sigrid", "Frida", "Eline", "Nora", "Emma", "Thea"]
last_names = ["Hansen", "Johansen", "Olsen", "Larsen", "Andersen", "Pedersen", "Nilsen", "Kristiansen",
              "Jensen", "Karlsen", "Johnsen", "Pettersen", "Eriksen", "Berg", "Haugen", "Hagen",
              "Johannessen", "Andreassen", "Jacobsen", "Dahl", "Jorgensen", "Henriksen", "Lund",
              "Halvorsen", "Sorensen", "Jakobsen", "Moen", "Gundersen", "Iversen", "Strand"]

counties = ["Oslo", "Vestland", "Rogaland", "Troms og Finnmark", "Nordland", "Troendelag",
            "Moere og Romsdal", "Agder", "Vestfold og Telemark", "Viken", "Innlandet"]
municipalities = {
    "Oslo": ["Oslo"],
    "Vestland": ["Bergen", "Askoy", "Stord", "Voss"],
    "Rogaland": ["Stavanger", "Sandnes", "Haugesund", "Sola"],
    "Troms og Finnmark": ["Tromso", "Alta", "Hammerfest", "Harstad"],
    "Nordland": ["Bodo", "Narvik", "Mo i Rana", "Sortland"],
    "Troendelag": ["Trondheim", "Steinkjer", "Stjordal", "Levanger"],
    "Moere og Romsdal": ["Aalesund", "Molde", "Kristiansund", "Volda"],
    "Agder": ["Kristiansand", "Arendal", "Grimstad", "Mandal"],
    "Vestfold og Telemark": ["Drammen", "Skien", "Tonsberg", "Sandefjord"],
    "Viken": ["Fredrikstad", "Sarpsborg", "Moss", "Halden"],
    "Innlandet": ["Hamar", "Lillehammer", "Gjovik", "Elverum"]
}

policyholders = []
for i in range(1, 301):
    gender = random.choice(["M", "F"])
    if gender == "M":
        name = f"{random.choice(first_names_m)} {random.choice(last_names)}"
    else:
        name = f"{random.choice(first_names_f)} {random.choice(last_names)}"
    county = random.choice(counties)
    muni = random.choice(municipalities[county])
    age = random.randint(22, 75)
    risk = random.choices(["low", "medium", "high"], weights=[50, 35, 15])[0]
    credit = random.randint(550, 850) if risk == "low" else random.randint(450, 750) if risk == "medium" else random.randint(350, 650)
    since = date(random.randint(2010, 2024), random.randint(1, 12), random.randint(1, 28))

    policyholders.append((
        f"PH{i:04d}", name, age, gender, county, muni, str(since), risk, credit
    ))

schema_ph = StructType([
    StructField("policyholder_id", StringType()), StructField("full_name", StringType()),
    StructField("age", IntegerType()), StructField("gender", StringType()),
    StructField("county", StringType()), StructField("municipality", StringType()),
    StructField("customer_since", StringType()), StructField("risk_segment", StringType()),
    StructField("credit_score", IntegerType())
])
df_ph = spark.createDataFrame(policyholders, schema_ph)
df_ph = df_ph.withColumn("customer_since", df_ph.customer_since.cast("date"))
df_ph.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.policyholders")
print(f"Policyholders: {df_ph.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Policies (500 rows)

# COMMAND ----------

products = {
    "home": ["Fremtind Hjem Pluss", "Fremtind Hjem Standard"],
    "motor": ["Fremtind Bil Pluss", "Fremtind Bil Standard", "Fremtind Bil Kasko"],
    "travel": ["Fremtind Reise", "Fremtind Reise Familie"],
    "liability": ["Fremtind Ansvar"],
    "accident": ["Fremtind Ulykke", "Fremtind Ulykke Barn"]
}
premium_ranges = {"home": (4000, 18000), "motor": (6000, 25000), "travel": (1500, 5000), "liability": (2000, 8000), "accident": (1500, 6000)}
deductible_ranges = {"home": (3000, 10000), "motor": (4000, 12000), "travel": (1000, 3000), "liability": (2000, 6000), "accident": (1000, 4000)}
coverage_ranges = {"home": (2000000, 10000000), "motor": (500000, 3000000), "travel": (200000, 1000000), "liability": (1000000, 5000000), "accident": (500000, 3000000)}

policies = []
ph_ids = [f"PH{i:04d}" for i in range(1, 301)]
for i in range(1, 501):
    ph_id = random.choice(ph_ids)
    ptype = random.choices(["home", "motor", "travel", "liability", "accident"], weights=[30, 35, 15, 10, 10])[0]
    product = random.choice(products[ptype])
    start = date(random.randint(2022, 2025), random.randint(1, 12), random.randint(1, 28))
    end = date(start.year + 1, start.month, min(start.day, 28))
    premium = round(random.uniform(*premium_ranges[ptype]), 2)
    deductible = round(random.uniform(*deductible_ranges[ptype]), 2)
    coverage = round(random.uniform(*coverage_ranges[ptype]), 2)
    status = random.choices(["active", "expired", "cancelled"], weights=[65, 25, 10])[0]
    uw_score = round(random.uniform(0.2, 0.98), 2)

    policies.append((
        f"POL-{start.year}-{i:05d}", ph_id, ptype, product, str(start), str(end),
        premium, deductible, coverage, status, uw_score
    ))

schema_pol = StructType([
    StructField("policy_id", StringType()), StructField("policyholder_id", StringType()),
    StructField("policy_type", StringType()), StructField("product_name", StringType()),
    StructField("start_date", StringType()), StructField("end_date", StringType()),
    StructField("annual_premium", DoubleType()), StructField("deductible", DoubleType()),
    StructField("coverage_amount", DoubleType()), StructField("status", StringType()),
    StructField("underwriting_score", DoubleType())
])
df_pol = spark.createDataFrame(policies, schema_pol)
df_pol = df_pol.withColumn("start_date", df_pol.start_date.cast("date")).withColumn("end_date", df_pol.end_date.cast("date"))
df_pol.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.policies")
print(f"Policies: {df_pol.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Claims (800 rows with rich free-text descriptions)

# COMMAND ----------

claim_types = ["water_damage", "collision", "theft", "fire", "personal_injury", "weather_damage", "vandalism", "glass_damage", "liability", "travel_medical"]

# 40+ realistic claim description templates with Norwegian locations
descriptions = {
    "water_damage": [
        "Water pipe burst in basement on {date_str} during frost period. Extensive water damage to flooring and walls in two rooms. Estimated repair cost {amount} NOK. Plumber confirmed frozen pipe was root cause.",
        "Dishwasher leak discovered after returning from weekend cabin trip. Water had been running for approximately 48 hours. Damage to kitchen floor, lower cabinets, and downstairs neighbor ceiling. Emergency plumber called.",
        "Bathroom flooding due to cracked tile grout around shower. Water seeped through to living room below over several weeks. Mold discovered during inspection. Full bathroom renovation required. Estimated cost {amount} NOK.",
        "Hot water tank failure in utility room. Tank completely emptied onto floor. Water damage to flooring, baseboards, and stored items. Tank was 12 years old. Replaced same day by plumber.",
        "Roof leak during heavy rainfall in {location}. Water entering through damaged flashing around chimney. Ceiling damage in two bedrooms. Temporary tarp applied until roofer available.",
        "Washing machine supply hose burst while away at work. Significant water damage to laundry room and adjacent hallway. Laminate flooring warped. Insurance adjuster visited {date_str}.",
    ],
    "collision": [
        "Rear-end collision at {location} on {date_str}. Other driver admitted fault. Bumper and trunk damage. No injuries reported. Police report filed.",
        "Side collision in roundabout at {location}. Other vehicle failed to yield. Door panel and fender damage on driver side. Minor whiplash reported. Dashcam footage available.",
        "Hit parked car while reversing in shopping center parking at {location}. Scratches and dent on rear bumper of parked vehicle. Own bumper cracked. No witnesses but left note with contact details.",
        "Collision with deer on E6 near {location} at 21:30. Front bumper, hood, and headlight destroyed. Vehicle towed. No human injuries. Wildlife reported to police.",
        "Multi-vehicle chain collision on E18 near {location} during icy conditions. Front and rear damage. Three vehicles involved. Police and ambulance attended. Minor neck pain reported.",
        "T-bone collision at intersection in {location}. Other driver ran red light. Significant damage to passenger side. Two passengers taken to hospital for observation. Police report ref available.",
    ],
    "theft": [
        "Theft of bicycle from locked storage room in apartment building at {location}. High-value e-bike purchased 6 months ago for {amount} NOK. Building security camera footage provided.",
        "Burglary at residential property in {location} on {date_str}. Entry through forced back door. Stolen items: laptop, jewelry, and camera equipment. Total estimated value {amount} NOK. Police report filed.",
        "Theft of skis from locked ski rack at {location} resort. Two pairs of cross-country skis and poles. Value {amount} NOK. Reported to resort security and police.",
        "Car break-in at Gardermoen airport long-term parking. Window smashed, laptop bag and sunglasses stolen from front seat. No personal documents in vehicle. Police report filed immediately.",
        "Package theft from building entrance in {location}. Delivered package confirmed by PostNord tracking but not found. Contains electronics ordered online worth {amount} NOK.",
        "Outboard motor stolen from boat at {location} marina overnight. Security chain cut. Motor was Yamaha 50HP, 2 years old, value {amount} NOK. Marina has no camera coverage of that dock.",
    ],
    "fire": [
        "Kitchen fire caused by unattended cooking on {date_str}. Fire department responded within 8 minutes. Damage limited to kitchen area but smoke damage throughout apartment. Estimated {amount} NOK.",
        "Electrical fire in fuse box at residential property in {location}. Fire contained to utility room. Smoke damage throughout ground floor. Family evacuated safely. Electrician confirmed faulty wiring as cause.",
        "Candle fire in living room on {date_str}. Curtains caught fire from unattended candle. Quick response limited damage to window area and ceiling. Smoke damage in adjacent rooms.",
        "Garage fire from charging electric bicycle battery. Fire spread to stored items. One car damaged by heat and smoke. Fire department report confirms lithium battery failure.",
        "Chimney fire in cabin at {location}. Fire spread to roof structure. Partial roof collapse. Cabin uninhabitable. Fire investigation confirmed inadequate chimney maintenance.",
    ],
    "personal_injury": [
        "Slip and fall on icy sidewalk outside {location} shopping center on {date_str}. Fractured wrist confirmed by X-ray at hospital. Six weeks in cast. Unable to work for 4 weeks.",
        "Workplace injury at warehouse in {location}. Heavy box fell from shelf onto foot. Broken toe and bruised metatarsal. Emergency room visit. Four weeks reduced work capacity.",
        "Sports injury during football match at {location}. ACL tear confirmed by MRI. Surgery scheduled. Expected 9-12 months recovery. Referred to specialist.",
        "Dog bite incident at {location} park. Required 8 stitches to forearm. Tetanus shot administered. Dog owner identified and contacted. Medical expenses {amount} NOK.",
        "Cycling accident on {location} bicycle path. Hit pothole, fell and broke collarbone. Helmet prevented head injury. Surgery required for plate insertion. 8 weeks recovery.",
    ],
    "weather_damage": [
        "Storm damage to roof tiles during winter storm on {date_str}. Multiple tiles displaced, water ingress to attic. Temporary tarp applied. Three contractor quotes obtained, ranging from {amount} to {amount2} NOK.",
        "Tree fell on garage during severe storm in {location}. Structural damage to roof and one wall. Car inside sustained minor dents. Tree removal and structural repair needed.",
        "Hail damage to vehicle parked outside during summer storm in {location}. Multiple dents on hood, roof, and trunk. Paintless dent removal quoted at {amount} NOK.",
        "Flooding in basement after extreme rainfall in {location}. Municipal drainage system overwhelmed. 30cm standing water. Damage to stored items, flooring, and electrical installations.",
        "Lightning strike to residential property in {location}. Electrical surge destroyed TV, router, heat pump controller, and charging station. No structural fire. Electrician inspection completed.",
    ],
    "vandalism": [
        "Vehicle keyed while parked on street in {location}. Deep scratches along entire driver side. No witnesses. Police report filed. Full respray required, estimated {amount} NOK.",
        "Graffiti on building facade at {location}. Professional cleaning attempted but paint removal needed. Quotes obtained from two contractors.",
        "Mailbox destroyed by fireworks on New Year's Eve in {location}. Replacement mailbox and post needed. Minor damage to front garden fence.",
    ],
    "glass_damage": [
        "Windshield cracked by stone on E6 near {location}. Full replacement needed for heated windshield with rain sensor. Autoglass appointment booked.",
        "Window broken by football in {location} residential area. Double-glazed window needs full replacement. Children identified, parents contacted.",
        "Patio door glass shattered due to thermal stress on {date_str}. Factory defect suspected. Replacement ordered. Temporary boarding installed.",
    ],
    "liability": [
        "Water leak from apartment above damaged ceiling and wall in {location}. Upstairs neighbor's washing machine was source. Repair cost {amount} NOK. Neighbor's insurance contacted.",
        "Guest tripped on uneven paving stone at residential property in {location}. Ankle sprain requiring physiotherapy. Guest seeking compensation for medical expenses.",
        "Dog damaged neighbor's garden furniture and plants in {location}. Dog escaped through open gate. Neighbor requesting {amount} NOK compensation. Photos of damage provided.",
    ],
    "travel_medical": [
        "Travel medical emergency in Spain. Hospitalized for 3 days with acute appendicitis. Surgery performed at Hospital Costa del Sol. Total medical costs EUR {eur_amount}. Medical evacuation not required.",
        "Food poisoning during holiday in Greece requiring 2 days hospitalization. IV fluids and medication administered. Hotel arranged extended stay. Medical costs EUR {eur_amount}.",
        "Skiing accident in Austria. Fractured tibia on slope. Helicopter rescue to Innsbruck hospital. Surgery with titanium rod. Medical costs EUR {eur_amount}. Repatriation flight arranged.",
        "Allergic reaction during business trip to London. Anaphylaxis treated at A&E. Overnight observation. EpiPen prescribed. Medical costs GBP {gbp_amount}. Flight rebooked.",
    ]
}

# Fraud description templates (more vague, inconsistent)
fraud_descriptions = [
    "Claimant reports slip and fall in parking lot at {location}. Medical documentation shows minor back strain. Three weeks sick leave claimed. Timeline inconsistent with injury severity described. No witnesses available.",
    "Burglary reported at property in {location} on {date_str}. Extensive list of stolen electronics and jewelry totaling {amount} NOK. No signs of forced entry. Alarm system was reportedly disabled for maintenance. Receipts for stolen items unavailable.",
    "Vehicle collision reported on remote road near {location}. No other vehicle involved. Claimant states animal crossing caused swerve. Damage pattern inconsistent with described scenario. No dashcam despite claiming to have one installed.",
    "Water damage claim at rental property in {location}. Tenant reports pipe burst while on holiday for 2 weeks. Damage seems extensive for the described timeline. Property was listed for sale prior to claim.",
    "Theft of high-value watch reported during travel to {location}. Watch allegedly purchased 3 months ago for {amount} NOK but no receipt available. Hotel room showed no signs of break-in. Travel companions unaware of the item.",
    "Fire damage to outdoor storage shed at {location}. Multiple high-value items listed as destroyed. No photos of items prior to fire. Shed had no electricity supply despite claimant stating electrical fault. Fire investigation inconclusive.",
]

locations = ["Bergen", "Oslo", "Stavanger", "Trondheim", "Tromso", "Drammen", "Kristiansand",
             "Fredrikstad", "Bodo", "Aalesund", "Hamar", "Lillehammer", "Tonsberg", "Sarpsborg",
             "Sandnes", "Haugesund", "Molde", "Narvik", "Alta", "Halden", "Gjovik", "Moss"]

months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

policy_ids = [p[0] for p in policies]
policy_ph_map = {p[0]: p[1] for p in policies}
policy_type_map = {p[0]: p[2] for p in policies}

claims = []
for i in range(1, 801):
    pol_id = random.choice(policy_ids)
    ph_id = policy_ph_map[pol_id]
    ptype = policy_type_map[pol_id]

    # Map policy type to likely claim types
    type_weights = {
        "home": {"water_damage": 35, "fire": 15, "theft": 20, "weather_damage": 15, "vandalism": 5, "liability": 10},
        "motor": {"collision": 50, "glass_damage": 20, "theft": 10, "weather_damage": 10, "vandalism": 10},
        "travel": {"travel_medical": 50, "theft": 30, "personal_injury": 20},
        "liability": {"liability": 60, "personal_injury": 20, "water_damage": 20},
        "accident": {"personal_injury": 70, "collision": 20, "weather_damage": 10},
    }
    weights = type_weights.get(ptype, {ct: 10 for ct in claim_types})
    available_types = list(weights.keys())
    type_probs = [weights[ct] for ct in available_types]
    ctype = random.choices(available_types, weights=type_probs)[0]

    claim_date = date(random.randint(2023, 2026), random.randint(1, 12), random.randint(1, 28))
    if claim_date > date(2026, 4, 10):
        claim_date = date(2026, random.randint(1, 4), random.randint(1, 10))

    location = random.choice(locations)
    month_str = months[claim_date.month - 1]
    date_str = f"{month_str} {claim_date.day}, {claim_date.year}"

    # Decide if fraud
    is_fraud = random.random() < 0.05
    if is_fraud:
        template = random.choice(fraud_descriptions)
        amount = random.randint(50000, 500000)
    else:
        templates = descriptions.get(ctype, descriptions["water_damage"])
        template = random.choice(templates)
        amount = random.randint(5000, 300000)

    desc = template.format(
        date_str=date_str, location=location,
        amount=f"{amount:,}".replace(",", " "),
        amount2=f"{int(amount * 1.4):,}".replace(",", " "),
        eur_amount=f"{random.randint(2000, 25000):,}".replace(",", " "),
        gbp_amount=f"{random.randint(1500, 15000):,}".replace(",", " ")
    )

    amount_claimed = round(random.uniform(5000, 500000), 2)
    if is_fraud:
        amount_claimed = round(random.uniform(80000, 800000), 2)
    paid_ratio = random.uniform(0.5, 1.0) if not is_fraud else random.uniform(0.0, 0.3)
    amount_paid = round(amount_claimed * paid_ratio, 2)

    status = random.choices(["approved", "denied", "pending", "under_review"],
                           weights=[55, 10, 20, 15] if not is_fraud else [10, 40, 20, 30])[0]
    adjuster = f"ADJ-{random.randint(1, 30):03d}"
    county = random.choice(counties)

    claims.append((
        f"CLM-{claim_date.year}-{i:05d}", pol_id, ph_id, f"{claim_date} {random.randint(6,22)}:{random.randint(0,59):02d}:00",
        ctype, desc, amount_claimed, amount_paid, status, adjuster, county, is_fraud
    ))

schema_cl = StructType([
    StructField("claim_id", StringType()), StructField("policy_id", StringType()),
    StructField("policyholder_id", StringType()), StructField("claim_date", StringType()),
    StructField("claim_type", StringType()), StructField("description", StringType()),
    StructField("amount_claimed", DoubleType()), StructField("amount_paid", DoubleType()),
    StructField("status", StringType()), StructField("adjuster_id", StringType()),
    StructField("county", StringType()), StructField("fraud_flag", BooleanType())
])
df_cl = spark.createDataFrame(claims, schema_cl)
df_cl = df_cl.withColumn("claim_date", df_cl.claim_date.cast("timestamp"))
df_cl.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.claims")
print(f"Claims: {df_cl.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Premiums (1200 rows)

# COMMAND ----------

premiums = []
for i, pol in enumerate(policies):
    pol_id = pol[0]
    annual = pol[6]  # annual_premium
    start = date.fromisoformat(pol[4])
    quarterly = round(annual / 4, 2)

    for q in range(4):
        q_start = date(start.year, ((start.month - 1 + q * 3) % 12) + 1, 1)
        q_end_month = ((q_start.month - 1 + 3) % 12) + 1
        q_end_year = q_start.year + (1 if q_end_month < q_start.month else 0)
        q_end = date(q_end_year, q_end_month, 1) - timedelta(days=1)

        pay_status = random.choices(["paid", "overdue", "pending"], weights=[85, 10, 5])[0]
        pay_date = q_start + timedelta(days=random.randint(0, 15)) if pay_status == "paid" else None

        premiums.append((
            f"PREM-{i*4+q+1:05d}", pol_id, str(q_start), str(q_end), quarterly,
            pay_status, str(pay_date) if pay_date else None
        ))

        if len(premiums) >= 1200:
            break
    if len(premiums) >= 1200:
        break

schema_pr = StructType([
    StructField("premium_id", StringType()), StructField("policy_id", StringType()),
    StructField("period_start", StringType()), StructField("period_end", StringType()),
    StructField("premium_amount", DoubleType()), StructField("payment_status", StringType()),
    StructField("payment_date", StringType())
])
df_pr = spark.createDataFrame(premiums[:1200], schema_pr)
df_pr = df_pr.withColumn("period_start", df_pr.period_start.cast("date")).withColumn("period_end", df_pr.period_end.cast("date")).withColumn("payment_date", df_pr.payment_date.cast("date"))
df_pr.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.premiums")
print(f"Premiums: {df_pr.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Customer Feedback (200 rows)

# COMMAND ----------

positive_feedback = [
    "Claim was handled very quickly, impressed with the service. Adjuster was professional and empathetic.",
    "Excellent response time. From filing to payout took only 5 business days. Will recommend Fremtind.",
    "Very happy with the claims process. The mobile app made it easy to upload photos and track progress.",
    "Second time filing a claim with Fremtind. Both times the process was smooth and transparent.",
    "Great customer service on the phone. Agent explained everything clearly and set expectations well.",
    "Impressed by how fast the damage assessment was scheduled. Only 2 days after filing the claim.",
    "The online portal for tracking claim status is very useful. Always knew where things stood.",
    "Fair settlement amount. Appreciated the detailed explanation of how the amount was calculated.",
    "Quick and painless process for windshield replacement. Autoglass partner was professional.",
    "Happy with the travel insurance coverage. Hospital costs abroad were handled directly by Fremtind.",
]

negative_feedback = [
    "Waited 3 weeks for a response on my water damage claim. Unacceptable given the urgency of the situation.",
    "Claim was denied without adequate explanation. The letter referenced clauses I was never informed about.",
    "Very slow process. Took over 2 months to get a resolution on a straightforward collision claim.",
    "Adjuster seemed to be looking for reasons to deny rather than help. Felt like I was fighting my own insurance company.",
    "Phone wait times are terrible. Waited 45 minutes only to be transferred twice. Still no resolution.",
    "Settlement offer was significantly below the actual repair cost. Had to argue for weeks to get a fair amount.",
    "The mobile app crashed twice while I was trying to file a claim. Had to call instead.",
    "Premium increased by 30% after one small claim. Feels like punishment for using the insurance I pay for.",
    "Received conflicting information from two different agents about what my policy covers.",
    "Damage assessment was rescheduled three times. Each time I had to take time off work.",
]

neutral_feedback = [
    "Claim processed within the stated timeframe. Nothing exceptional but adequate service.",
    "Received my payout. Amount was lower than expected but within the policy terms.",
    "Called to ask about my coverage. Agent was helpful but could not answer all my questions.",
    "Filed claim through the app. Process was straightforward. Waiting for assessment.",
    "Received annual policy renewal. Premium unchanged. No complaints.",
]

channels = ["email", "phone", "web", "app"]
claim_ids = [c[0] for c in claims]

feedback = []
for i in range(1, 201):
    ph_id = random.choice(ph_ids)
    fb_date = date(random.randint(2024, 2026), random.randint(1, 12), random.randint(1, 28))
    if fb_date > date(2026, 4, 10):
        fb_date = date(2026, random.randint(1, 4), random.randint(1, 10))
    channel = random.choice(channels)
    sentiment = random.choices(["positive", "negative", "neutral"], weights=[40, 35, 25])[0]
    if sentiment == "positive":
        text = random.choice(positive_feedback)
    elif sentiment == "negative":
        text = random.choice(negative_feedback)
    else:
        text = random.choice(neutral_feedback)
    related = random.choice(claim_ids) if random.random() > 0.3 else None

    feedback.append((f"FB-{i:04d}", ph_id, str(fb_date), channel, text, related))

schema_fb = StructType([
    StructField("feedback_id", StringType()), StructField("policyholder_id", StringType()),
    StructField("feedback_date", StringType()), StructField("channel", StringType()),
    StructField("feedback_text", StringType()), StructField("related_claim_id", StringType())
])
df_fb = spark.createDataFrame(feedback, schema_fb)
df_fb = df_fb.withColumn("feedback_date", df_fb.feedback_date.cast("date"))
df_fb.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.customer_feedback")
print(f"Customer feedback: {df_fb.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Risk Features (300 rows — one per policyholder)

# COMMAND ----------

risk_features = []
for i in range(1, 301):
    ph_id = f"PH{i:04d}"
    # Find this policyholder's info
    ph_data = policyholders[i-1]
    age = ph_data[2]
    county = ph_data[4]
    credit = ph_data[8]
    since = date.fromisoformat(ph_data[6])
    tenure = 2026 - since.year

    # Count claims for this policyholder
    ph_claims = [c for c in claims if c[2] == ph_id]
    total_claims = len(ph_claims)
    total_amount = sum(c[6] for c in ph_claims)
    avg_amount = total_amount / total_claims if total_claims > 0 else 0.0

    # Count policies
    ph_policies = [p for p in policies if p[1] == ph_id]
    policy_count = len(ph_policies)

    # Months since last claim
    if ph_claims:
        last_claim = max(date.fromisoformat(c[3][:10]) for c in ph_claims)
        months_since = (date(2026, 4, 1) - last_claim).days // 30
    else:
        months_since = random.randint(12, 60)

    # Risk score v1: simple weighted formula
    risk_v1 = round(min(1.0, max(0.0,
        0.3 * (total_claims / max(tenure, 1)) +
        0.2 * (1 - credit / 850) +
        0.2 * (1 - min(months_since, 36) / 36) +
        0.15 * (age < 30 or age > 65) +
        0.15 * (total_amount / 500000 if total_amount > 0 else 0)
    )), 4)

    has_alarm = random.random() > 0.6
    vehicle_age = random.randint(0, 18)

    risk_features.append((
        ph_id, age, tenure, total_claims, round(total_amount, 2), round(avg_amount, 2),
        months_since, policy_count, county, risk_v1, credit, has_alarm, vehicle_age
    ))

schema_rf = StructType([
    StructField("policyholder_id", StringType()), StructField("age", IntegerType()),
    StructField("tenure_years", IntegerType()), StructField("total_claims_count", IntegerType()),
    StructField("total_claims_amount", DoubleType()), StructField("avg_claim_amount", DoubleType()),
    StructField("months_since_last_claim", IntegerType()), StructField("policy_count", IntegerType()),
    StructField("county", StringType()), StructField("risk_score_v1", DoubleType()),
    StructField("credit_score", IntegerType()), StructField("has_home_alarm", BooleanType()),
    StructField("vehicle_age_years", IntegerType())
])
df_rf = spark.createDataFrame(risk_features, schema_rf)
df_rf.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.risk_features")
print(f"Risk features: {df_rf.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 'policyholders' as table_name, COUNT(*) as row_count FROM ${catalog}.${schema}.policyholders
# MAGIC UNION ALL SELECT 'policies', COUNT(*) FROM ${catalog}.${schema}.policies
# MAGIC UNION ALL SELECT 'claims', COUNT(*) FROM ${catalog}.${schema}.claims
# MAGIC UNION ALL SELECT 'premiums', COUNT(*) FROM ${catalog}.${schema}.premiums
# MAGIC UNION ALL SELECT 'customer_feedback', COUNT(*) FROM ${catalog}.${schema}.customer_feedback
# MAGIC UNION ALL SELECT 'risk_features', COUNT(*) FROM ${catalog}.${schema}.risk_features
# MAGIC ORDER BY table_name
