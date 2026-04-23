"""
AI Symptom Checker - Flask Backend
Uses dataset-driven inference (no external API keys required)
"""
import json
import math
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

ALLOWED_ORIGINS = {
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:5000",
    "http://localhost:5000",
}


@app.after_request
def add_cors_headers(response):
    """Allow local frontend origins to call API routes."""
    if request.path.startswith("/api/"):
        origin = request.headers.get("Origin", "")
        if origin in ALLOWED_ORIGINS:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

# ── Load dataset ──────────────────────────────────────────────────────────────
with open("data/medical_data.json", "r") as f:
    DATA = json.load(f)

DISEASE_PROFILES  = DATA["disease_profiles"]   # {disease: {symptoms: {sym: freq}, sample_count}}
PRECAUTIONS       = DATA["precautions"]         # {disease_lower: [prec1, prec2, ...]}
SEVERITY_MAP      = DATA["severity_map"]        # {symptom: weight 1-7}
ALL_SPECIALISTS   = DATA["all_specialists"]     # {disease: specialist_name}
AGE_RISK          = DATA["age_risk"]            # {age_group: [diseases]}
SYMPTOM_LIST      = DATA["symptom_list"]        # flat list of all symptom names


# ── Helper functions ──────────────────────────────────────────────────────────

SPECIALIST_RULES = [
    ("Cardiologist", ["heart", "cardiac", "hypertension", "arrhythmia", "angina", "myocard", "coronary"]),
    ("Pulmonologist", ["lung", "respiratory", "asthma", "bronch", "pneumonia", "copd", "pleural"]),
    ("Gastroenterologist", ["stomach", "gastric", "liver", "hepat", "pancre", "colon", "bowel", "intestin", "gastro", "ulcer"]),
    ("Neurologist", ["brain", "neuro", "seizure", "epile", "stroke", "parkinson", "migraine", "headache", "dementia"]),
    ("Dermatologist", ["skin", "dermat", "eczema", "psoriasis", "acne", "rash", "urticaria"]),
    ("Orthopedist", ["fracture", "joint", "bone", "arthritis", "spine", "muscle", "tendon", "ligament", "back pain"]),
    ("ENT Specialist", ["ear", "nose", "throat", "sinus", "tonsil", "laryng", "pharyng", "otitis"]),
    ("Ophthalmologist", ["eye", "vision", "retina", "cornea", "glaucoma", "cataract"]),
    ("Nephrologist", ["kidney", "renal", "urinary", "nephro"]),
    ("Urologist", ["prostate", "bladder", "urolog", "testicular", "penile"]),
    ("Gynecologist", ["ovary", "uter", "pregnan", "vag", "menstrual", "cervix", "endometri"]),
    ("Pediatrician", ["child", "infant", "pediatric", "newborn"]),
    ("Endocrinologist", ["diabet", "thyroid", "hormone", "pituitary", "adrenal"]),
    ("Oncologist", ["cancer", "tumor", "carcinoma", "leukemia", "lymphoma", "malignan"]),
    ("Psychiatrist", ["anxiety", "depress", "panic", "bipolar", "schizo", "psycho", "mental"]),
    ("Infectious Disease Specialist", ["infection", "viral", "bacterial", "sepsis", "tb", "tuberculosis", "hiv", "fever"]),
]


def resolve_specialist(disease: str, symptoms: list[str] | None = None) -> str:
    """
    Resolve specialist using dataset mapping first, then keyword rules.
    This improves diseases that default to General Physician.
    """
    mapped = ALL_SPECIALISTS.get(disease) or ALL_SPECIALISTS.get(disease.lower())
    if mapped and mapped != "General Physician":
        return mapped

    name = disease.lower()
    for specialist, keywords in SPECIALIST_RULES:
        if any(keyword in name for keyword in keywords):
            return specialist

    if symptoms:
        symptom_text = " ".join(symptoms).lower()
        for specialist, keywords in SPECIALIST_RULES:
            if any(keyword in symptom_text for keyword in keywords):
                return specialist

    return mapped or "General Physician"

def get_age_group(age: int) -> str:
    if age < 13:   return "child"
    if age < 20:   return "teen"
    if age < 60:   return "adult"
    return "senior"


def symptom_severity_score(symptoms: list[str]) -> dict:
    """Return overall severity level (low/medium/high/critical) and individual weights."""
    weights = {}
    for sym in symptoms:
        w = SEVERITY_MAP.get(sym.lower(), 3)   # default mid-weight
        weights[sym] = w
    avg = sum(weights.values()) / len(weights) if weights else 0
    if avg >= 5.5:   level = "critical"
    elif avg >= 4:   level = "high"
    elif avg >= 2.5: level = "medium"
    else:            level = "low"
    return {"level": level, "average": round(avg, 2), "weights": weights}


def naive_bayes_score(symptoms: list[str], age_group: str) -> list[dict]:
    """
    Score each disease using a Naive Bayes-inspired approach:
      log P(disease | symptoms) ∝ sum_sym log P(sym | disease)
    Returns top-N results with probability estimates.
    """
    high_risk_diseases = set(AGE_RISK.get(age_group, []))
    scores = {}

    min_match_prob = 0.25 if len(symptoms) == 1 else 0.15

    for disease, profile in DISEASE_PROFILES.items():
        sym_probs = profile["symptoms"]
        if not sym_probs:
            continue

        log_score = 0.0
        matched = 0
        for sym in symptoms:
            p = sym_probs.get(sym, 0.01)   # Laplace smoothing
            log_score += math.log(p + 1e-9)
            if p > min_match_prob:
                matched += 1

        if matched == 0:
            continue

        # Age modifier (+5% boost for age-relevant diseases)
        age_boost = 1.05 if disease in high_risk_diseases else 1.0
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
        specialist = resolve_specialist(disease, symptoms)
        prec_key = disease.lower()
        precautions = PRECAUTIONS.get(prec_key, ["Consult a doctor", "Rest and hydrate", "Monitor symptoms"])
        results.append({
            "disease": disease.title(),
            "disease_key": disease,
            "probability": pct,
            "matched_symptoms": matched,
            "specialist": specialist,
            "precautions": precautions,
        })

    return results[:5]


def format_symptom_suggestions(partial: str, limit: int = 10) -> list[str]:
    """Autocomplete-style search through symptom list."""
    p = partial.lower().strip()
    if len(p) < 2:
        return []
    matches = [s for s in SYMPTOM_LIST if p in s.lower()]
    return sorted(matches, key=lambda s: (not s.lower().startswith(p), len(s)))[:limit]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/symptoms/search")
def search_symptoms():
    query = request.args.get("q", "")
    return jsonify(format_symptom_suggestions(query))


@app.route("/api/analyze", methods=["POST"])
def analyze():
    body = request.get_json(force=True)
    age      = int(body.get("age", 25))
    symptoms = body.get("symptoms", [])
    gender   = body.get("gender", "unknown")

    if not symptoms:
        return jsonify({"error": "No symptoms provided"}), 400

    age_group = get_age_group(age)
    severity  = symptom_severity_score(symptoms)
    results   = naive_bayes_score(symptoms, age_group)

    return jsonify({
        "age_group": age_group,
        "gender": gender,
        "severity": severity,
        "results": results,
        "symptom_count": len(symptoms),
    })


@app.route("/api/stats")
def stats():
    return jsonify({
        "total_diseases": len(DISEASE_PROFILES),
        "total_symptoms": len(SYMPTOM_LIST),
        "diseases_with_precautions": len(PRECAUTIONS),
    })


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    print("\n" + "="*60)
    print("Running built-in tests")
    print("="*60)

    test_cases = [
        {
            "name": "Asthma-like symptoms (adult)",
            "age": 35, "gender": "female",
            "symptoms": ["cough", "wheezing", "shortness of breath", "chest tightness"]
        },
        {
            "name": "Flu/cold symptoms (child)",
            "age": 8, "gender": "male",
            "symptoms": ["fever", "nasal congestion", "cough", "fatigue", "headache"]
        },
        {
            "name": "Anxiety symptoms (teen)",
            "age": 17, "gender": "female",
            "symptoms": ["anxiety and nervousness", "palpitations", "shortness of breath", "insomnia"]
        },
        {
            "name": "Diabetes-like symptoms (senior)",
            "age": 65, "gender": "male",
            "symptoms": ["frequent urination", "excessive appetite", "fatigue", "thirst", "weakness"]
        },
        {
            "name": "Eye issue",
            "age": 42, "gender": "male",
            "symptoms": ["eye redness", "pain in eye", "diminished vision", "eye burns or stings"]
        },
    ]

    passed = 0
    for tc in test_cases:
        age_group = get_age_group(tc["age"])
        severity  = symptom_severity_score(tc["symptoms"])
        results   = naive_bayes_score(tc["symptoms"], age_group)
        top       = results[0] if results else None

        status = "✓" if top else "✗"
        if top:
            passed += 1
        print(f"\n{status} [{tc['name']}]")
        print(f"   Age: {tc['age']} ({age_group}) | Severity: {severity['level']} (avg {severity['average']})")
        if top:
            print(f"   Top result: {top['disease']} ({top['probability']}%) → {top['specialist']}")
            if len(results) > 1:
                print(f"   Also: {results[1]['disease']} ({results[1]['probability']}%), {results[2]['disease'] if len(results)>2 else ''}")
        else:
            print("   No results found")

    print(f"\n{'='*60}")
    print(f"Tests passed: {passed}/{len(test_cases)}")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_tests()
    print("Starting Flask server at http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
