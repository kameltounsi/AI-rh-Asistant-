from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from pathlib import Path
import re
import fitz
import numpy as np
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

MODEL_DIR = BASE_DIR / "artifacts/sentence_transformer_model"
model = SentenceTransformer(str(MODEL_DIR))

RAW_WEIGHTS = {
    "semantic": 0.70,
    "keywords": 0.15,
    "education": 0.10,
    "language": 0.50
}

TOTAL_WEIGHT = sum(RAW_WEIGHTS.values())
WEIGHTS = {k: v / TOTAL_WEIGHT for k, v in RAW_WEIGHTS.items()}

LANGUAGES = {
    "français": ["français", "francais", "french"],
    "anglais": ["anglais", "english"],
    "arabe": ["arabe", "arabic"],
    "allemand": ["allemand", "german"],
    "espagnol": ["espagnol", "spanish"],
    "italien": ["italien", "italian"]
}

EDUCATION_LEVELS = {
    "bac": 1,
    "bts": 2,
    "technicien supérieur": 2,
    "licence": 3,
    "bachelor": 3,
    "bac+3": 3,
    "master": 5,
    "mastère": 5,
    "mastere": 5,
    "ingénieur": 5,
    "ingenieur": 5,
    "bac+5": 5,
    "doctorat": 8,
    "phd": 8
}

DOMAIN_SKILLS = [
    "qualité", "controle qualite", "assurance qualite", "audit", "audit interne",
    "non conformite", "8d", "capa", "amdec", "ishikawa", "5 why", "spc",
    "lean", "kaizen", "iso 9001", "iatf 16949", "sap", "excel", "excel avance",
    "reporting", "kpi", "production", "supply chain", "logistique", "stock",
    "python", "java", "javascript", "typescript", "react", "angular",
    "spring boot", "node.js", "api", "flask", "fastapi", "docker",
    "postgresql", "mysql", "mongodb", "machine learning", "deep learning",
    "nlp", "tensorflow", "pytorch", "pandas", "numpy", "faiss",
    "finance", "comptabilite", "marketing", "seo", "communication",
    "gestion de projet", "management", "leadership"
]

STOPWORDS = {
    "nous", "recherchons", "recherche", "un", "une", "des", "les", "avec",
    "pour", "dans", "sur", "et", "ou", "de", "du", "la", "le", "en",
    "au", "aux", "poste", "profil", "candidat", "candidate", "missions",
    "responsabilites", "experience", "formation", "minimum", "bonne",
    "bon", "solide", "maitrise", "maitrisant", "travail", "equipe",
    "page", "langues", "exigees"
}

def normalize_text(text):
    text = text.lower()
    replacements = {
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "à": "a", "â": "a",
        "ç": "c",
        "ù": "u", "û": "u",
        "ô": "o",
        "î": "i", "ï": "i",
        "’": "'", "–": "-", "—": "-"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

def clean_text(text):
    text = normalize_text(text)
    text = re.sub(r"---\s*page\s*\d+\s*---", " ", text)
    text = re.sub(r"\bpage\s*\d+\b", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_pdf_text(path):
    doc = fitz.open(str(path))
    pages = []

    for page in doc:
        text = page.get_text("text", sort=True)
        if not text or len(text.strip()) < 30:
            blocks = page.get_text("blocks")
            text = "\n".join([b[4] for b in blocks if len(b) > 4])
        pages.append(text)

    return "\n".join(pages).strip()

def extract_keywords(text, max_terms=60):
    text_norm = clean_text(text)
    found = set()

    for skill in DOMAIN_SKILLS:
        skill_norm = normalize_text(skill)
        if re.search(r"(?<!\w)" + re.escape(skill_norm) + r"(?!\w)", text_norm):
            found.add(skill_norm)

    words = text_norm.split()

    for n in [3, 2]:
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i+n])
            parts = phrase.split()

            if len(phrase) < 4 or len(phrase) > 45:
                continue

            if any(p in STOPWORDS for p in parts):
                continue

            found.add(phrase)

    return sorted(list(found))[:max_terms]

def extract_languages(text):
    text_norm = normalize_text(text)
    found = []

    for lang, variants in LANGUAGES.items():
        for variant in variants:
            if normalize_text(variant) in text_norm:
                found.append(lang)
                break

    return sorted(list(set(found)))

def extract_experience(text):
    text_norm = normalize_text(text)
    matches = re.findall(r"(\d+)\s*(?:ans|annees|annee)", text_norm)
    years = [int(x) for x in matches if 0 <= int(x) <= 40]
    return max(years) if years else 0

def extract_education(text):
    text_norm = normalize_text(text)
    levels = []

    for keyword, level in EDUCATION_LEVELS.items():
        if normalize_text(keyword) in text_norm:
            levels.append(level)

    return max(levels) if levels else 0

def ratio_score(candidate, required):
    if required <= 0:
        return 1.0
    return min(candidate / required, 1.0)

def decision(score):
    if score >= 75:
        return "Présélection"
    if score >= 60:
        return "Revue manuelle"
    return "Non prioritaire"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/rank-candidates", methods=["POST"])
def rank_candidates():
    job_description = request.form.get("job_description", "")
    files = request.files.getlist("files")

    if not job_description.strip():
        return jsonify({"error": "Job description required"}), 400

    if not files:
        return jsonify({"error": "Upload CVs"}), 400

    job_keywords = extract_keywords(job_description)
    job_languages = extract_languages(job_description)
    required_education = extract_education(job_description)
    required_experience = extract_experience(job_description)

    job_embedding = model.encode(
        [job_description],
        normalize_embeddings=True
    ).astype("float32")

    results = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            continue

        path = UPLOAD_DIR / file.filename
        file.save(path)

        cv_text = extract_pdf_text(path)

        cv_keywords = extract_keywords(cv_text)
        cv_languages = extract_languages(cv_text)
        cv_education = extract_education(cv_text)
        cv_experience = extract_experience(cv_text)

        cv_embedding = model.encode(
            [cv_text],
            normalize_embeddings=True
        ).astype("float32")

        semantic_score = float(np.dot(cv_embedding, job_embedding.T)[0][0])
        semantic_score = max(0, min(semantic_score, 1))

        matched_keywords = sorted(list(set(cv_keywords) & set(job_keywords)))
        missing_keywords = sorted(list(set(job_keywords) - set(cv_keywords)))
        keyword_score = len(matched_keywords) / max(1, len(job_keywords)) if job_keywords else 1.0

        matched_languages = sorted(list(set(cv_languages) & set(job_languages)))
        missing_languages = sorted(list(set(job_languages) - set(cv_languages)))
        language_score = len(matched_languages) / max(1, len(job_languages)) if job_languages else 1.0

        education_score = ratio_score(cv_education, required_education)

        final_score = (
            WEIGHTS["semantic"] * semantic_score +
            WEIGHTS["keywords"] * keyword_score +
            WEIGHTS["education"] * education_score +
            WEIGHTS["language"] * language_score
        ) * 100

        final_score = round(final_score, 2)

        explanation = (
            f"Le score est calculé selon la formule demandée : "
            f"score sémantique = 0.70, compétences = 0.15, éducation = 0.10, langues = 0.50. "
            f"Comme la somme des poids est 1.45, les poids sont normalisés automatiquement "
            f"pour obtenir un score final sur 100. "
            f"Le candidat obtient {round(semantic_score * 100, 2)}% en similarité sémantique, "
            f"{round(keyword_score * 100, 2)}% en compétences, "
            f"{round(education_score * 100, 2)}% en éducation et "
            f"{round(language_score * 100, 2)}% en langues."
        )

        results.append({
            "filename": file.filename,
            "score": final_score,
            "decision": decision(final_score),

            "semantic_score": round(semantic_score * 100, 2),
            "keyword_score": round(keyword_score * 100, 2),
            "education_score": round(education_score * 100, 2),
            "language_score": round(language_score * 100, 2),

            "raw_weights": RAW_WEIGHTS,
            "normalized_weights": {
                "semantic": round(WEIGHTS["semantic"] * 100, 2),
                "keywords": round(WEIGHTS["keywords"] * 100, 2),
                "education": round(WEIGHTS["education"] * 100, 2),
                "language": round(WEIGHTS["language"] * 100, 2)
            },

            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
            "cv_keywords": cv_keywords,
            "job_keywords": job_keywords,

            "matched_languages": matched_languages,
            "missing_languages": missing_languages,
            "cv_languages": cv_languages,
            "job_languages": job_languages,

            "required_education": required_education,
            "cv_education": cv_education,
            "required_experience": required_experience,
            "cv_experience": cv_experience,

            "explanation": explanation,
            "preview": cv_text[:1500],
            "length": len(cv_text)
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return jsonify({
        "job_keywords": job_keywords,
        "job_languages": job_languages,
        "required_education": required_education,
        "required_experience": required_experience,
        "weights": {
            "raw": RAW_WEIGHTS,
            "normalized": {
                "semantic": round(WEIGHTS["semantic"] * 100, 2),
                "keywords": round(WEIGHTS["keywords"] * 100, 2),
                "education": round(WEIGHTS["education"] * 100, 2),
                "language": round(WEIGHTS["language"] * 100, 2)
            }
        },
        "best": results[0] if results else None,
        "ranking": results
    })

if __name__ == "__main__":
    app.run(debug=True)