# MediScan AI — Symptom Checker

An AI-powered symptom checker built entirely on local medical datasets.  
**No API keys required.** Runs fully offline after setup.

---

## Project Structure

```
symptom_checker/
├── app.py                          ← Flask backend (API + inference engine)
├── test_symptom_checker.py         ← Standalone test suite
├── requirements.txt
├── data/
│   ├── medical_data.json           ← Pre-processed knowledge base (auto-generated)
│   ├── Disease_precaution.csv      ← Original: 41 diseases × 4 precautions
│   ├── Final_Augmented_dataset.csv ← Original: 773 diseases × 377 symptoms
│   └── Symptom_severity.csv        ← Original: 133 symptoms × severity weight
└── templates/
    └── index.html                  ← Frontend chat UI
```

---

## Datasets Used

| Dataset | Source | Records |
|---|---|---|
| `Final_Augmented_dataset_Diseases_and_Symptoms.csv` | Kaggle / public health | 246,945 rows, 773 diseases, 377 symptoms |
| `Disease_precaution.csv` | Kaggle | 41 diseases, 4 precautions each |
| `Symptom-severity.csv` | Kaggle | 133 symptoms with severity weights (1–7) |

### Additional recommended datasets
- **symptom_Description.csv** — `https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset`
- **Training.csv / Testing.csv** — `https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning`
- **disease_Description.csv** — `https://www.kaggle.com/datasets/niyarrbarman/symptom2disease`

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run tests first
```bash
python test_symptom_checker.py
```
Expected output: **30/30 tests passed**

### 3. Start the server
```bash
python app.py
```

### 4. Open your browser
```
http://localhost:5000
```

---

## How It Works

### Inference Engine (Naïve Bayes)

Given a set of user-reported symptoms S = {s₁, s₂, …, sₙ}:

```
log P(disease | S) ∝ Σᵢ log P(sᵢ | disease)
```

Where `P(sᵢ | disease)` is estimated from the dataset as:
```
P(sᵢ | disease) = frequency of sᵢ among all cases of disease
```

Laplace smoothing (ε = 0.01) prevents zero probabilities for unseen symptoms.  
An **age modifier (+5%)** boosts diseases known to be more prevalent in the patient's age group.

### Severity Score

Each reported symptom has a pre-labelled weight (1 = mild, 7 = critical).  
The mean weight maps to one of four severity levels:

| Average weight | Level    |
|---|---|
| < 2.5          | 🟢 Low    |
| 2.5 – 4        | 🟡 Medium |
| 4 – 5.5        | 🔴 High   |
| ≥ 5.5          | 🚨 Critical |

### Doctor Specialization

Each disease is mapped to a specialist via:
1. An explicit dictionary of 60+ common diseases
2. Rule-based keyword matching for the remaining 700+ diseases (e.g., disease name contains "lung" → Pulmonologist)

---

## API Reference

### `GET /api/stats`
Returns dataset statistics.

```json
{ "total_diseases": 773, "total_symptoms": 377, "diseases_with_precautions": 41 }
```

### `GET /api/symptoms/search?q=<query>`
Autocomplete symptom search. Returns up to 10 matches.

```json
["headache", "head injury", "head pain"]
```

### `POST /api/analyze`
Body:
```json
{
  "age": 35,
  "gender": "female",
  "symptoms": ["cough", "wheezing", "shortness of breath"]
}
```
Response:
```json
{
  "age_group": "adult",
  "gender": "female",
  "severity": { "level": "medium", "average": 3.3, "weights": {...} },
  "results": [
    {
      "disease": "Asthma",
      "disease_key": "asthma",
      "probability": 100.0,
      "matched_symptoms": 3,
      "specialist": "Pulmonologist",
      "precautions": ["avoid triggers", "use inhaler", ...]
    }
  ],
  "symptom_count": 3
}
```

---

## Disclaimer

MediScan AI is for **informational purposes only**.  
It does **not** constitute medical advice, diagnosis, or treatment.  
Always consult a qualified healthcare professional.
