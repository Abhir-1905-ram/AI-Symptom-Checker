"""
test_symptom_checker.py
Standalone test suite — run: python test_symptom_checker.py
"""
import json, math, sys, os

# ─── Load dataset ────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "medical_data.json")
with open(DATA_PATH) as f:
    DATA = json.load(f)

DISEASE_PROFILES = DATA["disease_profiles"]
PRECAUTIONS      = DATA["precautions"]
SEVERITY_MAP     = DATA["severity_map"]
ALL_SPECIALISTS  = DATA["all_specialists"]
AGE_RISK         = DATA["age_risk"]
SYMPTOM_LIST     = DATA["symptom_list"]


# ─── Core logic (copy from app.py so tests are self-contained) ───────────────
def get_age_group(age):
    if age < 13:   return "child"
    if age < 20:   return "teen"
    if age < 60:   return "adult"
    return "senior"


def symptom_severity_score(symptoms):
    weights = {sym: SEVERITY_MAP.get(sym.lower(), 3) for sym in symptoms}
    avg = sum(weights.values()) / len(weights) if weights else 0
    if avg >= 5.5:   level = "critical"
    elif avg >= 4:   level = "high"
    elif avg >= 2.5: level = "medium"
    else:            level = "low"
    return {"level": level, "average": round(avg, 2), "weights": weights}


def naive_bayes_score(symptoms, age_group):
    high_risk = set(AGE_RISK.get(age_group, []))
    scores = {}
    min_match_prob = 0.25 if len(symptoms) == 1 else 0.15
    for disease, profile in DISEASE_PROFILES.items():
        sym_probs = profile["symptoms"]
        if not sym_probs:
            continue
        log_score = 0.0
        matched = 0
        for sym in symptoms:
            p = sym_probs.get(sym, 0.01)
            log_score += math.log(p + 1e-9)
            if p > min_match_prob:
                matched += 1
        if matched == 0:
            continue
        age_boost = 1.05 if disease in high_risk else 1.0
        raw = math.exp(log_score / len(symptoms)) * age_boost
        scores[disease] = (raw, matched)

    if not scores:
        return []

    ranked = sorted(scores.items(), key=lambda x: (-x[1][1], -x[1][0], x[0]))[:10]
    total_raw = sum(raw for _, (raw, _) in ranked)
    if total_raw == 0:
        return []
    results = []
    for disease, (raw, matched) in ranked:
        pct = round((raw / total_raw) * 100, 1)
        specialist = ALL_SPECIALISTS.get(disease, "General Physician")
        precautions = PRECAUTIONS.get(disease.lower(), ["Consult a doctor"])
        results.append({
            "disease": disease.title(),
            "disease_key": disease,
            "probability": pct,
            "matched_symptoms": matched,
            "specialist": specialist,
            "precautions": precautions,
        })
    return results[:5]


def symptom_search(q, limit=10):
    p = q.lower().strip()
    if len(p) < 2:
        return []
    matches = [s for s in SYMPTOM_LIST if p in s.lower()]
    return sorted(matches, key=lambda s: (not s.lower().startswith(p), len(s)))[:limit]


# ─── Test helpers ─────────────────────────────────────────────────────────────
PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m⚠\033[0m"

total = 0
passed = 0

def assert_true(condition, msg):
    global total, passed
    total += 1
    if condition:
        passed += 1
        print(f"  {PASS} {msg}")
    else:
        print(f"  {FAIL} {msg}")


# ─── Tests ─────────────────────────────────────────────────────────────────────

print("\n" + "="*65)
print("  MediScan AI — Test Suite")
print("="*65)

# 1. Dataset integrity
print("\n[1] Dataset Integrity")
assert_true(len(DISEASE_PROFILES) >= 700, f"Disease profiles loaded: {len(DISEASE_PROFILES)}")
assert_true(len(SYMPTOM_LIST) >= 300,     f"Symptoms loaded: {len(SYMPTOM_LIST)}")
assert_true(len(SEVERITY_MAP) >= 100,     f"Severity map loaded: {len(SEVERITY_MAP)}")
assert_true(len(ALL_SPECIALISTS) >= 700,  f"Specialists mapped: {len(ALL_SPECIALISTS)}")
assert_true(len(PRECAUTIONS) >= 40,       f"Precautions loaded: {len(PRECAUTIONS)}")

# 2. Age groups
print("\n[2] Age Group Classification")
assert_true(get_age_group(5)  == "child",  "Age 5 → child")
assert_true(get_age_group(15) == "teen",   "Age 15 → teen")
assert_true(get_age_group(35) == "adult",  "Age 35 → adult")
assert_true(get_age_group(70) == "senior", "Age 70 → senior")

# 3. Severity scoring
print("\n[3] Severity Scoring")
sev = symptom_severity_score(["fever", "cough", "fatigue"])
assert_true(sev["level"] in ["low","medium","high","critical"], f"Severity level valid: {sev['level']}")
assert_true(0 < sev["average"] <= 7, f"Average weight in range: {sev['average']}")
assert_true(len(sev["weights"]) == 3, "Weights for all 3 symptoms")

# 4. Symptom search / autocomplete
print("\n[4] Symptom Autocomplete")
results = symptom_search("head")
assert_true(len(results) > 0,            f"Search 'head' → {len(results)} results")
assert_true("headache" in results,       "Search 'head' includes 'headache'")
assert_true(results[0].startswith("head"), "Prefix matches come first")
assert_true(len(symptom_search("x")) == 0, "Short query (<2 chars) returns empty")

# 5. Inference: asthma-like symptoms
print("\n[5] Asthma-like Symptoms (adult 35)")
r = naive_bayes_score(["cough", "wheezing", "shortness of breath", "chest tightness"], "adult")
assert_true(len(r) > 0,               "Returns results")
top_diseases = [x["disease_key"] for x in r]
assert_true(any("asthma" in d for d in top_diseases), f"Asthma in top results: {top_diseases}")
assert_true(0 < r[0]["probability"] <= 100.0, f"Top result probability looks valid: {r[0]['probability']}")

# 6. Inference: anxiety (teen)
print("\n[6] Anxiety Symptoms (teen 16)")
r2 = naive_bayes_score(["anxiety and nervousness", "palpitations", "shortness of breath", "insomnia"], "teen")
assert_true(len(r2) > 0, "Returns results for anxiety symptoms")
assert_true(r2[0]["specialist"] is not None, f"Specialist assigned: {r2[0]['specialist']}")

# 7. Inference: fever/headache (child)
print("\n[7] Fever + Headache (child 8)")
r3 = naive_bayes_score(["fever", "headache", "nasal congestion", "cough"], "child")
assert_true(len(r3) > 0, "Returns results for cold/flu symptoms")
assert_true(r3[0]["matched_symptoms"] >= 1, f"Matched symptoms: {r3[0]['matched_symptoms']}")

# 8. Inference: empty symptoms
print("\n[8] Edge Cases")
r_empty = naive_bayes_score([], "adult")
assert_true(r_empty == [], "Empty symptoms → empty results")
r_single = naive_bayes_score(["fever"], "adult")
assert_true(isinstance(r_single, list), "Single symptom returns list")

# 9. Specialist coverage
print("\n[9] Specialist Coverage")
specialist_set = set(ALL_SPECIALISTS.values())
assert_true("Cardiologist" in specialist_set,   "Cardiologist present")
assert_true("Dermatologist" in specialist_set,  "Dermatologist present")
assert_true("Pulmonologist" in specialist_set,  "Pulmonologist present")
assert_true("General Physician" in specialist_set, "General Physician present")

# 10. Precaution data
print("\n[10] Precaution Data")
assert_true("malaria" in PRECAUTIONS,    "Malaria has precautions")
assert_true("diabetes" in PRECAUTIONS,   "Diabetes has precautions")
assert_true(isinstance(PRECAUTIONS.get("malaria"), list), "Precautions are lists")

# ─── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*65)
color = "\033[92m" if passed == total else "\033[93m"
print(f"  {color}Results: {passed}/{total} tests passed\033[0m")
print("="*65 + "\n")

if passed < total:
    sys.exit(1)
