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
    "baccalauréat": 1,
    "baccalaureat": 1,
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

STOPWORDS = {
    "nous", "recherchons", "recherche", "un", "une", "des", "les", "avec",
    "pour", "dans", "sur", "et", "ou", "de", "du", "la", "le", "en",
    "au", "aux", "minimum", "poste", "profil", "candidat", "candidate",
    "expérience", "experience", "formation", "maîtrisant", "maitrise",
    "maitriser", "compétences", "competences", "missions", "responsabilités",
    "responsabilites", "entreprise", "travail", "équipe", "equipe",
    "capable", "bonne", "bon", "solide", "connaissance", "connaissances",
    "exigé", "exige", "demandé", "demande", "souhaité", "souhaite"
}


def normalize_text(text: str) -> str:
    text = text.lower()
    replacements = {
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "à": "a", "â": "a",
        "ç": "c",
        "ù": "u", "û": "u",
        "ô": "o",
        "î": "i", "ï": "i"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def extract_pdf_text(path: Path) -> str:
    doc = fitz.open(str(path))
    pages = []

    for i, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True)

        if not text or len(text.strip()) < 30:
            blocks = page.get_text("blocks")
            text = "\n".join([b[4] for b in blocks if len(b) > 4])

        pages.append(f"\n--- PAGE {i} ---\n{text}")

    return "\n".join(pages).strip()


def extract_keywords(text: str, max_terms: int = 80):
    text_norm = normalize_text(text)
    text_norm = re.sub(r"[^a-z0-9+#.\s-]", " ", text_norm)
    text_norm = re.sub(r"\s+", " ", text_norm).strip()

    words = text_norm.split()
    candidates = set()

    for n in [1, 2, 3]:
        for i in range(len(words) - n + 1):
            expr = " ".join(words[i:i+n]).strip()

            if len(expr) < 3:
                continue

            parts = expr.split()

            if any(part in STOPWORDS for part in parts):
                continue

            if expr.isdigit():
                continue

            if len(expr) > 45:
                continue

            candidates.add(expr)

    priority_terms = []
    normal_terms = []

    for item in candidates:
        if any(char.isdigit() for char in item) or any(x in item for x in ["+", "#", "."]):
            priority_terms.append(item)
        elif len(item.split()) >= 2:
            priority_terms.append(item)
        else:
            normal_terms.append(item)

    final_terms = sorted(priority_terms) + sorted(normal_terms)
    return final_terms[:max_terms]


def extract_languages(text: str):
    text_norm = normalize_text(text)
    found = []

    for lang, variants in LANGUAGES.items():
        for variant in variants:
            if normalize_text(variant) in text_norm:
                found.append(lang)
                break

    return sorted(list(set(found)))


def extract_experience_years(text: str):
    text_norm = normalize_text(text)

    patterns = [
        r"(\d+)\s*(?:ans|annees|annee)\s*(?:d['’]?)?\s*(?:experience)?",
        r"experience\s*(?:de)?\s*(\d+)\s*(?:ans|annees|annee)",
        r"minimum\s*(\d+)\s*(?:ans|annees|annee)"
    ]

    years = []

    for pattern in patterns:
        for match in re.findall(pattern, text_norm):
            try:
                value = int(match)
                if 0 <= value <= 40:
                    years.append(value)
            except ValueError:
                pass

    return max(years) if years else 0


def extract_education_level(text: str):
    text_norm = normalize_text(text)
    levels = []

    for keyword, level in EDUCATION_LEVELS.items():
        if normalize_text(keyword) in text_norm:
            levels.append(level)

    return max(levels) if levels else 0


def ratio_score(candidate_value, required_value):
    if required_value <= 0:
        return 1.0
    return min(candidate_value / required_value, 1.0)


def get_decision(score):
    if score >= 75:
        return "Présélection"
    if score >= 55:
        return "Revue manuelle"
    return "Non prioritaire"


@app.route("/")
def index():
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
    required_experience = extract_experience_years(job_description)
    required_education = extract_education_level(job_description)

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
        cv_experience = extract_experience_years(cv_text)
        cv_education = extract_education_level(cv_text)

        cv_embedding = model.encode(
            [cv_text],
            normalize_embeddings=True
        ).astype("float32")

        semantic_score = float(np.dot(cv_embedding, job_embedding.T)[0][0])

        matched_keywords = sorted(list(set(cv_keywords) & set(job_keywords)))
        missing_keywords = sorted(list(set(job_keywords) - set(cv_keywords)))

        keyword_score = len(matched_keywords) / max(1, len(job_keywords)) if job_keywords else 1.0

        matched_languages = sorted(list(set(cv_languages) & set(job_languages)))
        missing_languages = sorted(list(set(job_languages) - set(cv_languages)))
        language_score = len(matched_languages) / max(1, len(job_languages)) if job_languages else 1.0

        experience_score = ratio_score(cv_experience, required_experience)
        education_score = ratio_score(cv_education, required_education)

        final_score = (
            0.60 * semantic_score +
            0.10 * keyword_score +
            0.10 * language_score +
            0.10 * experience_score +
            0.10 * education_score
        ) * 100

        final_score = round(final_score, 2)
        decision = get_decision(final_score)

        explanation = (
            f"Le score final est calculé avec 60% de similarité sémantique, "
            f"10% de correspondance des compétences/mots-clés, 10% langues, "
            f"10% expérience et 10% éducation. "
            f"Le candidat correspond à {len(matched_keywords)} mot(s)-clé(s) sur {len(job_keywords)}, "
            f"{len(matched_languages)} langue(s) sur {len(job_languages)}, "
            f"{cv_experience} an(s) d'expérience détectée(s) contre {required_experience} exigé(s), "
            f"et un niveau éducation estimé à {cv_education} contre {required_education} exigé."
        )

        results.append({
            "filename": file.filename,
            "score": final_score,
            "decision": decision,

            "semantic_score": round(semantic_score * 100, 2),
            "keyword_score": round(keyword_score * 100, 2),
            "language_score": round(language_score * 100, 2),
            "experience_score": round(experience_score * 100, 2),
            "education_score": round(education_score * 100, 2),

            "required_experience": required_experience,
            "cv_experience": cv_experience,
            "required_education": required_education,
            "cv_education": cv_education,

            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
            "cv_keywords": cv_keywords,

            "job_languages": job_languages,
            "cv_languages": cv_languages,
            "matched_languages": matched_languages,
            "missing_languages": missing_languages,

            "explanation": explanation,
            "preview": cv_text[:1500],
            "length": len(cv_text)
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return jsonify({
        "job_keywords": job_keywords,
        "job_languages": job_languages,
        "required_experience": required_experience,
        "required_education": required_education,
        "best": results[0] if results else None,
        "ranking": results
    })


if __name__ == "__main__":
    app.run(debug=True)