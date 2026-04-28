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


INDUSTRY_SKILLS = [
    "qualité", "contrôle qualité", "assurance qualité", "qualité client", "qualité fournisseur",
    "qualité système", "audit", "audit interne", "audit externe", "non-conformité",
    "réclamation client", "8d", "qrqc", "pdca", "capa", "plan d'action",
    "actions correctives", "actions préventives", "amélioration continue", "lean",
    "kaizen", "six sigma", "5 pourquoi", "5 why", "ishikawa", "amdec", "fmea",
    "apqp", "ppap", "spc", "msa", "iso 9001", "iatf 16949", "iso 14001",
    "iso 45001", "5s", "gemba", "poka yoke", "standardisation", "traçabilité",
    "conformité", "production", "supervision production", "ligne de production",
    "atelier", "manufacturing", "process", "processus", "industrialisation",
    "méthodes", "maintenance", "maintenance préventive", "maintenance corrective",
    "maintenance industrielle", "gestion de production", "ordonnancement",
    "planification", "planning", "pdp", "pic", "mrp", "kanban", "juste à temps",
    "temps de cycle", "cycle time", "takt time", "rendement", "productivité",
    "capacité", "charge capacité", "équilibrage de ligne", "line balancing",
    "rebuts", "scrap", "retouches", "rework", "arrêts de ligne", "downtime",
    "oee", "trs", "kpi", "tableau de bord", "dashboard", "ppm", "taux de défaut",
    "taux de rebuts", "taux de service", "otd", "otif", "efficience", "efficacité",
    "coût qualité", "coût de non qualité", "temps d'arrêt", "supply chain",
    "logistique", "approvisionnement", "stock", "gestion des stocks", "inventaire",
    "magasin", "réception", "expédition", "flux", "flux logistique", "flux matière",
    "transport", "livraison", "fournisseur", "achat", "achats", "procurement",
    "prévision", "forecast", "planification industrielle", "erp", "sap", "oracle",
    "sage", "mes", "gmao", "excel", "excel avancé", "power bi", "tableau",
    "vba", "sql", "reporting", "procédure", "instruction de travail",
    "mode opératoire", "fiche de poste", "fiche de contrôle", "plan de contrôle",
    "rapport qualité", "fiche non-conformité", "gamme de fabrication",
    "nomenclature", "bom", "dossier technique", "documentation technique",
    "hse", "santé sécurité", "sécurité", "environnement", "risques professionnels",
    "analyse des risques", "epi", "accident de travail", "ergonomie", "management",
    "management d'équipe", "leadership", "communication", "résolution de problèmes",
    "problem solving", "esprit d'équipe", "coordination", "formation",
    "animation d'équipe", "gestion des priorités", "autonomie", "rigueur",
    "data analysis", "analyse de données", "python", "pandas", "numpy",
    "machine learning", "intelligence artificielle", "automatisation", "api",
    "base de données", "postgresql", "mysql", "digitalisation", "spring boot",
    "react"
]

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
    "technicien supérieur": 2,
    "bts": 2,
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


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("é", "e").replace("è", "e").replace("ê", "e")
    text = text.replace("à", "a").replace("ç", "c").replace("ù", "u")
    text = text.replace("ô", "o").replace("î", "i").replace("ï", "i")
    return text


def extract_pdf_text(path: Path):
    doc = fitz.open(str(path))
    pages = []

    for i, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True)

        if not text or len(text.strip()) < 30:
            blocks = page.get_text("blocks")
            text = "\n".join([b[4] for b in blocks if len(b) > 4])

        pages.append(f"\n--- PAGE {i} ---\n{text}")

    return "\n".join(pages).strip()


def extract_skills(text):
    text_norm = normalize_text(text)
    found = []

    for skill in INDUSTRY_SKILLS:
        if normalize_text(skill) in text_norm:
            found.append(skill)

    return sorted(list(set(found)))


def extract_languages(text):
    text_norm = normalize_text(text)
    found = []

    for lang, variants in LANGUAGES.items():
        for variant in variants:
            if normalize_text(variant) in text_norm:
                found.append(lang)
                break

    return sorted(list(set(found)))


def extract_experience_years(text):
    text_norm = normalize_text(text)

    patterns = [
        r"(\d+)\s*(?:ans|annees|annee)\s*(?:d['’]?)?\s*(?:experience|expérience)",
        r"experience\s*(?:de)?\s*(\d+)\s*(?:ans|annees|annee)",
        r"minimum\s*(\d+)\s*(?:ans|annees|annee)",
        r"(\d+)\+?\s*(?:ans|annees|annee)"
    ]

    years = []

    for pattern in patterns:
        matches = re.findall(pattern, text_norm)
        for match in matches:
            try:
                years.append(int(match))
            except ValueError:
                pass

    return max(years) if years else 0


def extract_education_level(text):
    text_norm = normalize_text(text)
    levels = []

    for keyword, level in EDUCATION_LEVELS.items():
        if normalize_text(keyword) in text_norm:
            levels.append(level)

    return max(levels) if levels else 0


def score_ratio(candidate_value, required_value):
    if required_value <= 0:
        return 1.0
    return min(candidate_value / required_value, 1.0)


def get_decision(score):
    if score >= 75:
        return "Présélection"
    elif score >= 55:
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

    job_skills = extract_skills(job_description)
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

        cv_skills = extract_skills(cv_text)
        cv_languages = extract_languages(cv_text)
        cv_experience = extract_experience_years(cv_text)
        cv_education = extract_education_level(cv_text)

        cv_embedding = model.encode(
            [cv_text],
            normalize_embeddings=True
        ).astype("float32")

        semantic_score = float(np.dot(cv_embedding, job_embedding.T)[0][0])

        matched_skills = sorted(list(set(cv_skills) & set(job_skills)))
        missing_skills = sorted(list(set(job_skills) - set(cv_skills)))
        skill_score = len(matched_skills) / max(1, len(job_skills)) if job_skills else 1.0

        matched_languages = sorted(list(set(cv_languages) & set(job_languages)))
        missing_languages = sorted(list(set(job_languages) - set(cv_languages)))
        language_score = len(matched_languages) / max(1, len(job_languages)) if job_languages else 1.0

        experience_score = score_ratio(cv_experience, required_experience)
        education_score = score_ratio(cv_education, required_education)

        final_score = (
            0.60 * semantic_score +
            0.10 * skill_score +
            0.10 * language_score +
            0.10 * experience_score +
            0.10 * education_score
        ) * 100

        final_score = round(final_score, 2)
        decision = get_decision(final_score)

        explanation = (
            f"Le score final est calculé selon : 60% similarité sémantique, "
            f"10% compétences, 10% langues exigées, 10% expérience et 10% éducation. "
            f"Similarité sémantique : {round(semantic_score * 100, 2)}%. "
            f"Le candidat possède {cv_experience} an(s) d'expérience détectée(s) "
            f"contre {required_experience} exigé(s), un niveau d'éducation estimé à {cv_education} "
            f"contre {required_education} exigé, {len(matched_skills)} compétence(s) correspondante(s) "
            f"sur {len(job_skills)} et {len(matched_languages)} langue(s) correspondante(s) "
            f"sur {len(job_languages)}."
        )

        results.append({
            "filename": file.filename,
            "score": final_score,
            "decision": decision,

            "semantic_score": round(semantic_score * 100, 2),
            "education_score": round(education_score * 100, 2),
            "experience_score": round(experience_score * 100, 2),
            "skill_score": round(skill_score * 100, 2),
            "language_score": round(language_score * 100, 2),

            "required_experience": required_experience,
            "cv_experience": cv_experience,
            "required_education": required_education,
            "cv_education": cv_education,

            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "cv_skills": cv_skills,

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
        "job_skills": job_skills,
        "job_languages": job_languages,
        "required_experience": required_experience,
        "required_education": required_education,
        "best": results[0] if results else None,
        "ranking": results
    })


if __name__ == "__main__":
    app.run(debug=True)