import subprocess, json, random, os
from datetime import date, timedelta

import argparse
parser = argparse.ArgumentParser(description="Generate insurance demo data on a Databricks workspace")
parser.add_argument("--profile", required=True, help="Databricks CLI profile name")
parser.add_argument("--warehouse-id", required=True, help="SQL warehouse ID")
parser.add_argument("--catalog", default="main", help="UC catalog name (default: main)")
parser.add_argument("--schema", default="insurance", help="Schema name (default: insurance)")
args = parser.parse_args()

PROFILE = args.profile
WH = args.warehouse_id
CAT = args.catalog
DB_CLI = "/opt/homebrew/bin/databricks"
ENV = {**os.environ, "DATABRICKS_CONFIG_PROFILE": PROFILE}

def run_sql(sql, label=""):
    result = subprocess.run(
        [DB_CLI, "api", "post", "/api/2.0/sql/statements", "--json", json.dumps({
            "statement": sql,
            "warehouse_id": WH,
            "wait_timeout": "50s"
        })],
        capture_output=True, text=True, env=ENV
    )
    try:
        d = json.loads(result.stdout)
        state = d.get("status", {}).get("state", "")
        if state == "SUCCEEDED":
            print(f"  OK: {label}")
            return True
        else:
            err = d.get("status", {}).get("error", {}).get("message", "")
            print(f"  FAIL: {label} - {err[:300]}")
            return False
    except:
        print(f"  ERROR: {label} - stdout: {result.stdout[:200]} stderr: {result.stderr[:200]}")
        return False

# ---- CREATE TABLES ----
print("=== Creating tables ===")
tables = {
    "policyholders": "policyholder_id STRING, full_name STRING, age INT, gender STRING, county STRING, municipality STRING, customer_since DATE, risk_segment STRING, credit_score INT",
    "policies": "policy_id STRING, policyholder_id STRING, policy_type STRING, product_name STRING, start_date DATE, end_date DATE, annual_premium DECIMAL(10,2), deductible DECIMAL(10,2), coverage_amount DECIMAL(12,2), status STRING, underwriting_score DECIMAL(4,2)",
    "claims": "claim_id STRING, policy_id STRING, policyholder_id STRING, claim_date TIMESTAMP, claim_type STRING, description STRING, amount_claimed DECIMAL(12,2), amount_paid DECIMAL(12,2), status STRING, adjuster_id STRING, county STRING, fraud_flag BOOLEAN",
    "premiums": "premium_id STRING, policy_id STRING, period_start DATE, period_end DATE, premium_amount DECIMAL(10,2), payment_status STRING, payment_date DATE",
    "customer_feedback": "feedback_id STRING, policyholder_id STRING, feedback_date DATE, channel STRING, feedback_text STRING, related_claim_id STRING",
    "risk_features": "policyholder_id STRING, age INT, tenure_years INT, total_claims_count INT, total_claims_amount DECIMAL(12,2), avg_claim_amount DECIMAL(12,2), months_since_last_claim INT, policy_count INT, county STRING, risk_score_v1 DOUBLE, credit_score INT, has_home_alarm BOOLEAN, vehicle_age_years INT"
}
for name, cols in tables.items():
    run_sql(f"CREATE OR REPLACE TABLE {CAT}.{args.schema}.{name} ({cols})", name)

# ---- GENERATE DATA ----
print("\n=== Generating data ===")

first_m = ["Ola","Erik","Lars","Jan","Per","Knut","Bjorn","Harald","Magnus","Anders","Tor","Svein","Geir","Jon","Trond","Morten","Rune","Thomas","Kristian","Hans","Simen","Markus","Petter","Henrik","Stian"]
first_f = ["Kari","Ingrid","Anne","Liv","Silje","Hilde","Marit","Bente","Tone","Astrid","Heidi","Gro","Randi","Ellen","Nina","Camilla","Lene","Ida","Mette","Berit","Solveig","Turid","Kristin","Maria","Sigrid"]
last_n = ["Hansen","Johansen","Olsen","Larsen","Andersen","Pedersen","Nilsen","Kristiansen","Jensen","Karlsen","Johnsen","Pettersen","Eriksen","Berg","Haugen","Hagen","Johannessen","Andreassen","Dahl","Jorgensen","Henriksen","Lund","Halvorsen","Sorensen","Moen","Gundersen","Iversen","Strand"]
counties = ["Oslo","Vestland","Rogaland","Troms og Finnmark","Nordland","Troendelag","Moere og Romsdal","Agder","Vestfold og Telemark","Viken","Innlandet"]
munis = {"Oslo":["Oslo"],"Vestland":["Bergen","Askoy"],"Rogaland":["Stavanger","Sandnes"],"Troms og Finnmark":["Tromso","Alta"],"Nordland":["Bodo","Narvik"],"Troendelag":["Trondheim","Steinkjer"],"Moere og Romsdal":["Aalesund","Molde"],"Agder":["Kristiansand","Arendal"],"Vestfold og Telemark":["Drammen","Skien"],"Viken":["Fredrikstad","Sarpsborg"],"Innlandet":["Hamar","Lillehammer"]}

def esc(s):
    return s.replace("'", "''")

# Policyholders - batch insert
print("Inserting policyholders (300 rows)...")
ph_data = []
for i in range(1, 301):
    g = random.choice(["M","F"])
    name = f"{random.choice(first_m if g=='M' else first_f)} {random.choice(last_n)}"
    county = random.choice(counties)
    muni = random.choice(munis[county])
    age = random.randint(22,75)
    risk = random.choices(["low","medium","high"], weights=[50,35,15])[0]
    credit = random.randint(550,850) if risk=="low" else random.randint(450,750) if risk=="medium" else random.randint(350,650)
    since = date(random.randint(2010,2024), random.randint(1,12), random.randint(1,28))
    ph_data.append(f"('PH{i:04d}','{esc(name)}',{age},'{g}','{esc(county)}','{esc(muni)}','{since}','{risk}',{credit})")

# Insert in batches of 50
for batch_start in range(0, len(ph_data), 50):
    batch = ph_data[batch_start:batch_start+50]
    sql = f"INSERT INTO {CAT}.{args.schema}.policyholders VALUES {','.join(batch)}"
    run_sql(sql, f"policyholders batch {batch_start//50+1}")

# Policies
print("Inserting policies (500 rows)...")
products = {"home":["Fremtind Hjem Pluss","Fremtind Hjem Standard"],"motor":["Fremtind Bil Pluss","Fremtind Bil Standard"],"travel":["Fremtind Reise"],"liability":["Fremtind Ansvar"],"accident":["Fremtind Ulykke"]}
prem_r = {"home":(4000,18000),"motor":(6000,25000),"travel":(1500,5000),"liability":(2000,8000),"accident":(1500,6000)}
ded_r = {"home":(3000,10000),"motor":(4000,12000),"travel":(1000,3000),"liability":(2000,6000),"accident":(1000,4000)}
cov_r = {"home":(2000000,10000000),"motor":(500000,3000000),"travel":(200000,1000000),"liability":(1000000,5000000),"accident":(500000,3000000)}

pol_data = []
pol_info = []  # Store for later use
for i in range(1, 501):
    ph_id = f"PH{random.randint(1,300):04d}"
    ptype = random.choices(["home","motor","travel","liability","accident"], weights=[30,35,15,10,10])[0]
    prod = random.choice(products[ptype])
    start = date(random.randint(2022,2025), random.randint(1,12), random.randint(1,28))
    end = date(start.year+1, start.month, min(start.day,28))
    prem = round(random.uniform(*prem_r[ptype]),2)
    ded = round(random.uniform(*ded_r[ptype]),2)
    cov = round(random.uniform(*cov_r[ptype]),2)
    status = random.choices(["active","expired","cancelled"], weights=[65,25,10])[0]
    uw = round(random.uniform(0.2,0.98),2)
    pol_id = f"POL-{start.year}-{i:05d}"
    pol_data.append(f"('{pol_id}','{ph_id}','{ptype}','{esc(prod)}','{start}','{end}',{prem},{ded},{cov},'{status}',{uw})")
    pol_info.append((pol_id, ph_id, ptype, prem))

for batch_start in range(0, len(pol_data), 50):
    batch = pol_data[batch_start:batch_start+50]
    sql = f"INSERT INTO {CAT}.{args.schema}.policies VALUES {','.join(batch)}"
    run_sql(sql, f"policies batch {batch_start//50+1}")

# Claims with rich descriptions
print("Inserting claims (800 rows)...")
locations = ["Bergen","Oslo","Stavanger","Trondheim","Tromso","Drammen","Kristiansand","Fredrikstad","Bodo","Aalesund","Hamar","Lillehammer","Tonsberg","Sarpsborg","Sandnes"]

desc_templates = {
    "water_damage": [
        "Water pipe burst in basement during frost period. Extensive water damage to flooring and walls. Plumber confirmed frozen pipe was root cause. Estimated repair cost {} NOK.",
        "Dishwasher leak discovered after weekend trip. Water running approximately 48 hours. Damage to kitchen floor and lower cabinets. Emergency plumber called.",
        "Bathroom flooding from cracked shower grout. Water seeped to room below. Mold discovered during inspection. Full renovation required.",
        "Hot water tank failure in utility room. Tank emptied onto floor. Damage to flooring and stored items. Tank was 12 years old.",
        "Roof leak during heavy rainfall in {}. Water entering through damaged chimney flashing. Ceiling damage in two bedrooms.",
        "Washing machine hose burst while away at work. Significant water damage to laundry room and hallway. Laminate flooring warped."
    ],
    "collision": [
        "Rear-end collision at {} on main road. Other driver admitted fault. Bumper and trunk damage. No injuries. Police report filed.",
        "Side collision in roundabout near {}. Other vehicle failed to yield. Door panel and fender damage. Minor whiplash reported. Dashcam footage available.",
        "Hit parked car while reversing at {} shopping center. Scratches and dent on rear bumper. Left note with contact details.",
        "Collision with moose on E6 near {}. Front bumper, hood and headlight destroyed. Vehicle towed. No human injuries.",
        "Multi-vehicle chain collision on E18 near {} during icy conditions. Front and rear damage. Police attended.",
        "T-bone collision at intersection in {}. Other driver ran red light. Significant passenger side damage."
    ],
    "theft": [
        "Theft of bicycle from locked storage room at {}. High-value e-bike purchased 6 months ago for {} NOK. Security footage provided.",
        "Burglary at residential property in {}. Entry through forced back door. Stolen: laptop, jewelry, camera equipment. Total value {} NOK.",
        "Theft of skis from locked rack at {} resort. Two pairs cross-country skis and poles. Value {} NOK.",
        "Car break-in at Gardermoen airport parking. Window smashed, laptop bag stolen. Police report filed.",
        "Package theft from building entrance in {}. Confirmed delivered by PostNord but not found. Electronics worth {} NOK."
    ],
    "fire": [
        "Kitchen fire caused by unattended cooking. Fire department responded. Damage limited to kitchen but smoke throughout. Estimated {} NOK.",
        "Electrical fire in fuse box at property in {}. Fire contained to utility room. Smoke damage throughout ground floor.",
        "Candle fire in living room. Curtains caught fire from unattended candle. Quick response limited damage. Smoke in adjacent rooms.",
        "Garage fire from charging e-bike battery. Spread to stored items. One car damaged by heat and smoke. Battery failure confirmed."
    ],
    "personal_injury": [
        "Slip and fall on icy sidewalk outside {} shopping center. Fractured wrist confirmed by X-ray. Six weeks in cast.",
        "Sports injury during football match at {}. ACL tear confirmed by MRI. Surgery scheduled. 9-12 months recovery.",
        "Cycling accident on {} bicycle path. Hit pothole, fell and broke collarbone. Helmet prevented head injury.",
        "Dog bite incident at {} park. Required 8 stitches to forearm. Tetanus shot administered."
    ],
    "weather_damage": [
        "Storm damage to roof tiles during winter storm. Multiple tiles displaced, water ingress to attic. Three quotes: {} to {} NOK.",
        "Tree fell on garage during severe storm in {}. Structural damage to roof and wall. Car inside sustained dents.",
        "Hail damage to vehicle parked outside during summer storm in {}. Multiple dents on hood, roof, trunk.",
        "Flooding in basement after extreme rainfall in {}. Municipal drainage overwhelmed. 30cm standing water.",
        "Lightning strike at property in {}. Surge destroyed TV, router, heat pump controller."
    ],
    "vandalism": [
        "Vehicle keyed while parked on street in {}. Deep scratches along entire driver side. Full respray needed, {} NOK.",
        "Graffiti on building facade at {}. Professional cleaning attempted. Paint removal needed."
    ],
    "glass_damage": [
        "Windshield cracked by stone on E6 near {}. Full replacement needed for heated windshield.",
        "Window broken by football in {} residential area. Double-glazed window needs replacement."
    ],
    "liability": [
        "Water leak from apartment above damaged ceiling in {}. Upstairs washing machine was source. Repair cost {} NOK.",
        "Guest tripped on uneven paving at property in {}. Ankle sprain requiring physiotherapy."
    ],
    "travel_medical": [
        "Medical emergency in Spain. Hospitalized 3 days with acute appendicitis. Surgery performed. Costs EUR {}.",
        "Food poisoning during holiday in Greece. 2 days hospitalization. IV fluids administered. Costs EUR {}.",
        "Skiing accident in Austria. Fractured tibia. Helicopter rescue to hospital. Surgery required. Costs EUR {}."
    ]
}

fraud_descs = [
    "Slip and fall reported at {}. Medical shows minor strain. Three weeks sick leave claimed. Timeline inconsistent with severity. No witnesses.",
    "Burglary at {}. Extensive electronics and jewelry totaling {} NOK. No forced entry signs. Alarm reportedly disabled. No receipts.",
    "Vehicle collision on remote road near {}. No other vehicle. Claims animal caused swerve. Damage inconsistent with scenario. No dashcam despite claiming one.",
    "Water damage at rental property in {}. Tenant reports pipe burst during 2-week holiday. Damage excessive for described timeline. Property was listed for sale.",
    "Theft of high-value watch during travel to {}. Purchased 3 months ago for {} NOK but no receipt. No break-in signs."
]

claims_data = []
claims_info = []
for i in range(1, 801):
    pol_idx = random.randint(0, len(pol_info)-1)
    pol_id, ph_id, ptype, _ = pol_info[pol_idx]

    type_map = {"home":"water_damage","motor":"collision","travel":"travel_medical","liability":"liability","accident":"personal_injury"}
    if random.random() < 0.6:
        ctype = type_map.get(ptype, "water_damage")
    else:
        ctype = random.choice(list(desc_templates.keys()))

    cdate = date(random.randint(2023,2026), random.randint(1,12), random.randint(1,28))
    if cdate > date(2026,4,10):
        cdate = date(2026, random.randint(1,3), random.randint(1,28))

    loc = random.choice(locations)
    amt = random.randint(10000, 400000)
    is_fraud = random.random() < 0.05

    if is_fraud:
        tmpl = random.choice(fraud_descs)
        try:
            desc = tmpl.format(loc, f"{amt:,}".replace(",", " "))
        except:
            desc = tmpl.format(loc)
    else:
        tmpls = desc_templates.get(ctype, desc_templates["water_damage"])
        tmpl = random.choice(tmpls)
        try:
            desc = tmpl.format(f"{amt:,}".replace(",", " "), loc, f"{int(amt*1.3):,}".replace(",", " "))
        except:
            try:
                desc = tmpl.format(loc, f"{amt:,}".replace(",", " "))
            except:
                try:
                    desc = tmpl.format(loc)
                except:
                    desc = tmpl.format(f"{amt:,}".replace(",", " "))

    amount_claimed = round(random.uniform(5000, 500000), 2)
    paid_ratio = random.uniform(0.5, 1.0) if not is_fraud else random.uniform(0.0, 0.3)
    amount_paid = round(amount_claimed * paid_ratio, 2)
    status = random.choices(["approved","denied","pending","under_review"], weights=[55,10,20,15] if not is_fraud else [10,40,20,30])[0]
    adj = f"ADJ-{random.randint(1,30):03d}"
    county = random.choice(counties)

    claims_data.append(f"('CLM-{cdate.year}-{i:05d}','{pol_id}','{ph_id}','{cdate} {random.randint(6,22)}:{random.randint(0,59):02d}:00','{ctype}','{esc(desc)}',{amount_claimed},{amount_paid},'{status}','{adj}','{esc(county)}',{str(is_fraud).lower()})")
    claims_info.append((f"CLM-{cdate.year}-{i:05d}", ph_id))

for batch_start in range(0, len(claims_data), 30):
    batch = claims_data[batch_start:batch_start+30]
    sql = f"INSERT INTO {CAT}.{args.schema}.claims VALUES {','.join(batch)}"
    run_sql(sql, f"claims batch {batch_start//30+1}")

# Premiums
print("Inserting premiums (1200 rows)...")
prem_data = []
for idx, (pol_id, _, _, annual) in enumerate(pol_info[:300]):
    quarterly = round(annual / 4, 2)
    start = date(random.randint(2023,2025), random.randint(1,12), 1)
    for q in range(4):
        m = ((start.month - 1 + q*3) % 12) + 1
        y = start.year + ((start.month - 1 + q*3) // 12)
        q_start = date(y, m, 1)
        q_end_m = ((m - 1 + 3) % 12) + 1
        q_end_y = y + (1 if q_end_m < m else 0)
        q_end = date(q_end_y, q_end_m, 1) - timedelta(days=1)
        pay_st = random.choices(["paid","overdue","pending"], weights=[85,10,5])[0]
        pay_d = f"'{q_start + timedelta(days=random.randint(0,15))}'" if pay_st == "paid" else "NULL"
        prem_data.append(f"('PREM-{idx*4+q+1:05d}','{pol_id}','{q_start}','{q_end}',{quarterly},'{pay_st}',{pay_d})")

for batch_start in range(0, min(len(prem_data),1200), 50):
    batch = prem_data[batch_start:batch_start+50]
    sql = f"INSERT INTO {CAT}.{args.schema}.premiums VALUES {','.join(batch)}"
    run_sql(sql, f"premiums batch {batch_start//50+1}")

# Customer feedback
print("Inserting customer_feedback (200 rows)...")
pos = ["Claim handled quickly, impressed with service. Adjuster was professional.",
       "Excellent response time. Filing to payout in 5 days. Will recommend Fremtind.",
       "Very happy with claims process. Mobile app made it easy to track progress.",
       "Great customer service on phone. Agent explained everything clearly.",
       "Fair settlement amount. Appreciated the detailed explanation.",
       "Quick and painless windshield replacement. Partner was professional."]
neg = ["Waited 3 weeks for response on water damage claim. Unacceptable.",
       "Claim denied without adequate explanation. Referenced unknown clauses.",
       "Very slow process. Over 2 months for straightforward collision claim.",
       "Phone wait times terrible. 45 minutes then transferred twice.",
       "Settlement far below actual repair cost. Argued for weeks.",
       "Premium increased 30 percent after one small claim. Feels punitive."]
neu = ["Claim processed within stated timeframe. Adequate service.",
       "Received payout. Amount lower than expected but within policy terms.",
       "Filed claim through app. Process straightforward. Awaiting assessment."]

fb_data = []
for i in range(1, 201):
    ph = f"PH{random.randint(1,300):04d}"
    fd = date(random.randint(2024,2026), random.randint(1,12), random.randint(1,28))
    if fd > date(2026,4,10): fd = date(2026, random.randint(1,3), random.randint(1,28))
    ch = random.choice(["email","phone","web","app"])
    sent = random.choices(["pos","neg","neu"], weights=[40,35,25])[0]
    text = random.choice(pos if sent=="pos" else neg if sent=="neg" else neu)
    rel = f"'{claims_info[random.randint(0,len(claims_info)-1)][0]}'" if random.random() > 0.3 else "NULL"
    fb_data.append(f"('FB-{i:04d}','{ph}','{fd}','{ch}','{esc(text)}',{rel})")

for batch_start in range(0, len(fb_data), 50):
    batch = fb_data[batch_start:batch_start+50]
    sql = f"INSERT INTO {CAT}.{args.schema}.customer_feedback VALUES {','.join(batch)}"
    run_sql(sql, f"feedback batch {batch_start//50+1}")

# Risk features
print("Inserting risk_features (300 rows)...")
rf_data = []
for i in range(1, 301):
    ph = f"PH{i:04d}"
    age = random.randint(22,75)
    tenure = random.randint(1,15)
    claims_ct = random.randint(0,8)
    total_amt = round(random.uniform(0, 600000), 2) if claims_ct > 0 else 0
    avg_amt = round(total_amt / claims_ct, 2) if claims_ct > 0 else 0
    months = random.randint(1,60) if claims_ct > 0 else random.randint(12,60)
    pol_ct = random.randint(1,5)
    county = random.choice(counties)
    risk = round(min(1.0, max(0.0, 0.3*(claims_ct/max(tenure,1)) + 0.2*(1-random.randint(450,850)/850) + 0.2*(1-min(months,36)/36) + 0.15*(age<30 or age>65) + 0.15*(total_amt/500000))), 4)
    credit = random.randint(450,850)
    alarm = random.choice(["true","false"])
    veh_age = random.randint(0,18)
    rf_data.append(f"('{ph}',{age},{tenure},{claims_ct},{total_amt},{avg_amt},{months},{pol_ct},'{esc(county)}',{risk},{credit},{alarm},{veh_age})")

for batch_start in range(0, len(rf_data), 50):
    batch = rf_data[batch_start:batch_start+50]
    sql = f"INSERT INTO {CAT}.{args.schema}.risk_features VALUES {','.join(batch)}"
    run_sql(sql, f"risk_features batch {batch_start//50+1}")

# Validate
print("\n=== Validation ===")
run_sql(f"SELECT 'policyholders' as t, COUNT(*) as c FROM {CAT}.{args.schema}.policyholders UNION ALL SELECT 'policies', COUNT(*) FROM {CAT}.{args.schema}.policies UNION ALL SELECT 'claims', COUNT(*) FROM {CAT}.{args.schema}.claims UNION ALL SELECT 'premiums', COUNT(*) FROM {CAT}.{args.schema}.premiums UNION ALL SELECT 'customer_feedback', COUNT(*) FROM {CAT}.{args.schema}.customer_feedback UNION ALL SELECT 'risk_features', COUNT(*) FROM {CAT}.{args.schema}.risk_features", "row counts")

print("\n=== DONE ===")
