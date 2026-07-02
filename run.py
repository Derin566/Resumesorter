"""
Candidate Scoring Pipeline
==========================
Reads candidates from a JSONL file, scores each candidate across several
dimensions (experience, title, skills via semantic concept matching, career
trajectory, and behavioral engagement signals), applies fraud/honeypot
penalties, and writes the top 100 ranked candidates to a CSV file.

Usage:
    python candidate_scoring_pipeline.py

Expects INPUT_FILE (candidates.jsonl) in the working directory, where each
line is a JSON object shaped roughly like:

{
  "candidate_id": "abc123",
  "profile": {
      "years_of_experience": 6,
      "current_title": "Senior Machine Learning Engineer"
  },
  "skills": [
      {"name": "LangChain", "proficiency": "advanced"},
      {"name": "Pinecone", "proficiency": "expert"}
  ],
  "career_history": [
      {"title": "ML Engineer", "company": "OpenAI",
       "description": "Shipped production RAG pipeline",
       "joined": "2022-01-01", "left": "2024-06-01"}
  ],
  "redrob_signals": {
      "open_to_work_flag": true,
      "recruiter_response_rate": 0.6,
      "interview_completion_rate": 0.8,
      "saved_by_recruiters_30d": 5,
      "profile_completeness_score": 85,
      "github_activity_score": 40,
      "notice_period_days": 30,
      "willing_to_relocate": true,
      "verified_email": true,
      "verified_phone": true
  }
}
"""

import json
import csv
import os
import re
from datetime import datetime
from heapq import nlargest

INPUT_FILE = "candidates.jsonl"
OUTPUT_FILE = "team_xxx.csv"

# ==============================================================================
# 1. SEMANTIC CONCEPT MAPPINGS
# ==============================================================================

# Maps messy real-world skill/keyword variations onto canonical, atomic concepts
# so that e.g. "LangChain", "Retrieval-Augmented Generation", and "RAG" all
# collapse into a single concept for scoring/dedup purposes.
SEMANTIC_SYNONYMS = {
    # Core Domain: Generative AI & Large Language Models
    "llm": ["large language model", "gpt", "openai", "anthropic", "claude", "cohere",
            "llama", "mistral", "gemini", "generative ai", "genai"],
    "fine-tuning llms": ["llm fine-tuning", "fine-tuning", "finetuning", "lora", "qlora",
                          "peft", "parameter-efficient fine-tuning", "sft", "rlhf", "dpo"],
    "rag": ["retrieval-augmented generation", "retrieval augmented generation", "langchain",
            "llama-index", "llamaindex", "huggingface", "transformers"],

    # Core Domain: Vector Search & Information Retrieval
    "vector database": ["pinecone", "weaviate", "qdrant", "milvus", "chromadb", "chroma",
                         "faiss", "vector search", "vector index", "dense retrieval", "vector"],
    "keyword search": ["elasticsearch", "opensearch", "bm25", "lucene", "solr",
                        "hybrid search", "sparse retrieval"],
    "retrieval": ["information retrieval", "dense retrieval", "neural search",
                  "search engine", "search pipeline", "embeddings", "embedding"],
    "ranking": ["learning to rank", "ranking models", "cross-encoder", "bi-encoder",
                "reranking", "rerank", "recommendation engine", "recommendation system",
                "recommender", "personalization", "matching engine"],

    # Supporting / infra concepts
    "python": ["python3", "py"],
    "nlp": ["natural language processing", "text mining"],
    "ml infra": ["bentoml", "mlops", "model serving", "inference server"],
}

CANONICAL_LOOKUP = {}
for canonical, variants in SEMANTIC_SYNONYMS.items():
    CANONICAL_LOOKUP[canonical] = canonical
    for variant in variants:
        CANONICAL_LOOKUP[variant] = canonical

# Base weight per matched canonical concept (before proficiency multiplier)
CONCEPT_WEIGHTS = {
    "fine-tuning llms": 40,
    "rag": 35,
    "vector database": 35,
    "ranking": 45,
    "retrieval": 35,
    "keyword search": 25,
    "llm": 20,
    "python": 25,
    "nlp": 10,
    "ml infra": 8,
}

GOOD_TITLES_WEIGHTS = {
    "ai engineer": 40, "machine learning engineer": 40, "ml engineer": 40,
    "applied scientist": 45, "search engineer": 45, "recommendation engineer": 45,
    "nlp engineer": 35, "data scientist": 25, "ai researcher": 25, "mlops engineer": 30,
}

BAD_TITLES = [
    "marketing manager", "operations manager", "accountant", "customer support",
    "hr manager", "civil engineer", "mechanical engineer", "scrum master",
    "product owner", "sales executive", "ui/ux designer",
]

PRODUCT_COMPANIES = [
    "google", "meta", "openai", "microsoft", "amazon", "netflix", "apple", "uber",
    "lyft", "airbnb", "stripe", "snowflake", "databricks", "cohere", "anthropic",
    "hugging face", "pinecone",
]
SERVICE_COMPANIES = ["tcs", "infosys", "wipro", "cognizant", "accenture", "capgemini",
                      "hcl", "tech mahindra"]

CAREER_KEYWORDS = {
    "embedding": 12, "vector": 12, "retrieval": 10, "ranking": 10,
    "llm": 8, "production": 8, "search": 8, "recommendation": 8,
    "evaluation": 6, "a/b": 6,
}

PROFICIENCY_MULTIPLIERS = {
    "beginner": 0.4,
    "intermediate": 0.8,
    "advanced": 1.1,
    "expert": 1.4,
}

SENIORITY_LEVELS = ["junior", "associate", "engineer", "senior", "lead",
                     "principal", "staff", "head", "director"]

# ==============================================================================
# 2. LIGHTWEIGHT TOKENIZATION / NORMALIZATION
# ==============================================================================

def nlp_normalize_and_tokenize(text):
    """Lowercase, strip punctuation noise, and extract unigram/bigram/trigram
    tokens so multi-word phrases like 'fine tuning llms' can be matched."""
    if not text:
        return set()
    text = text.lower().strip()
    text = re.sub(r'[^\w\s\-\/\+]', ' ', text)

    words = text.split()
    tokens = set(words)

    for i in range(len(words) - 1):
        tokens.add(f"{words[i]} {words[i + 1]}")
    for i in range(len(words) - 2):
        tokens.add(f"{words[i]} {words[i + 1]} {words[i + 2]}")

    return tokens


def extract_canonical_concepts(tokens):
    """Map raw tokens to a deduped set of canonical concept names."""
    found = set()
    for token in tokens:
        if token in CANONICAL_LOOKUP:
            found.add(CANONICAL_LOOKUP[token])
    return found


def contains_any(text, keywords):
    return any(k in text for k in keywords)

# ==============================================================================
# 3. SCORING MODULES
# ==============================================================================

def score_experience(profile):
    yoe = profile.get("years_of_experience", 0)
    if 5 <= yoe <= 9:
        return 30
    elif 4 <= yoe <= 12:
        return 15
    elif 1 <= yoe < 4:
        return 5
    return -15


def score_title(profile):
    title = profile.get("current_title", "")
    title_lower = title.lower()
    tokens = nlp_normalize_and_tokenize(title)

    score = 0
    for good_title, weight in GOOD_TITLES_WEIGHTS.items():
        if good_title in title_lower:
            score = max(score, weight)

    if contains_any(title_lower, BAD_TITLES):
        score -= 50

    if any(mod in tokens for mod in ["senior", "sr", "lead", "principal", "staff", "head"]):
        score += 15

    return score


def score_skills(candidate):
    """Score skills via semantic concept matching, deduping repeated concepts
    (e.g. 'Pinecone' and 'FAISS' both mapping to 'vector database' only count
    once), then apply a stack-synergy bonus for coherent skill combinations."""
    skills = candidate.get("skills", [])
    deduped_concepts = set()
    skill_score = 0

    for s in skills:
        name = s.get("name", "")
        prof = s.get("proficiency", "beginner")
        mult = PROFICIENCY_MULTIPLIERS.get(prof, 0.8)

        tokens = nlp_normalize_and_tokenize(name)
        concepts = extract_canonical_concepts(tokens)

        for concept in concepts:
            if concept not in deduped_concepts:
                deduped_concepts.add(concept)
                skill_score += CONCEPT_WEIGHTS.get(concept, 15) * mult

    # Stack A: Modern Neural RAG stack
    if ("llm" in deduped_concepts or "fine-tuning llms" in deduped_concepts) \
            and "vector database" in deduped_concepts:
        skill_score += 25

    # Stack B: Deep search & hybrid retrieval stack
    if "retrieval" in deduped_concepts and "ranking" in deduped_concepts \
            and "keyword search" in deduped_concepts:
        skill_score += 30

    return skill_score, deduped_concepts


def _parse_date(value):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except (ValueError, TypeError):
        return None


def analyze_career_history(candidate):
    """Score career trajectory: keyword relevance, company quality (product
    vs. service shops), tenure/job-hopping context, and vertical progression.
    Assumes history[0] is the most recent role (descending chronological)."""
    history = candidate.get("career_history", [])
    if not history:
        return {
            "score": 0,
            "avg_tenure_months": 0,
            "progression_bonus": 0,
            "job_hopping_penalty": 0,
            "production_experience": False,
        }

    career_score = 0
    total_months = 0
    tenure_count = 0
    highest_rank_idx = -1
    progression_bonus = 0
    production_experience = False

    for index, role in enumerate(history):
        # Time-decay: recent roles matter more than older ones
        recency_multiplier = 1.0 if index == 0 else (0.65 if index == 1 else 0.35)

        title = role.get("title", "")
        desc = role.get("description", "")
        company = role.get("company", "").lower()
        text = f"{title} {desc}".lower()

        for keyword, weight in CAREER_KEYWORDS.items():
            if keyword in text:
                career_score += weight * recency_multiplier

        if any(term in text for term in ("production", "shipped", "deployed", "launched")):
            production_experience = True

        if any(pc in company for pc in PRODUCT_COMPANIES):
            career_score += 10 * recency_multiplier
        elif any(sc in company for sc in SERVICE_COMPANIES):
            career_score -= 5 * recency_multiplier

        # Tenure calculation (defaults to 12 months if dates are missing/bad)
        start_dt = _parse_date(role.get("joined"))
        end_dt = _parse_date(role.get("left")) or datetime.now()
        if start_dt:
            months = max(0, (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month))
        else:
            months = 12
        total_months += months
        tenure_count += 1

        # Track vertical seniority progression across roles
        role_tokens = nlp_normalize_and_tokenize(title)
        rank_idx = -1
        for lvl_i, lvl in enumerate(SENIORITY_LEVELS):
            if lvl in role_tokens or lvl in title.lower():
                rank_idx = lvl_i
        if rank_idx > highest_rank_idx:
            if highest_rank_idx != -1:
                progression_bonus += 8
            highest_rank_idx = rank_idx

    avg_tenure = total_months / tenure_count if tenure_count else 0

    job_hopping_penalty = 0
    if avg_tenure < 10 and len(history) >= 3:
        job_hopping_penalty = 20
    elif avg_tenure < 14 and len(history) >= 4:
        job_hopping_penalty = 10

    career_score += progression_bonus
    career_score -= job_hopping_penalty
    if production_experience:
        career_score += 10

    return {
        "score": round(career_score, 4),
        "avg_tenure_months": round(avg_tenure, 1),
        "progression_bonus": progression_bonus,
        "job_hopping_penalty": job_hopping_penalty,
        "production_experience": production_experience,
    }


def score_behavior(signals):
    score = 0

    if signals.get("open_to_work_flag"):
        score += 10

    score += signals.get("recruiter_response_rate", 0) * 20
    score += signals.get("interview_completion_rate", 0) * 20
    score += min(signals.get("saved_by_recruiters_30d", 0), 20)
    score += signals.get("profile_completeness_score", 0) / 10

    github = signals.get("github_activity_score", -1)
    if github > 0:
        score += github / 5

    notice = signals.get("notice_period_days", 180)
    if notice <= 60:
        score += 10
    elif notice > 120:
        score -= 10

    if signals.get("willing_to_relocate"):
        score += 5
    if signals.get("verified_email"):
        score += 2
    if signals.get("verified_phone"):
        score += 2

    return score


def honeypot_penalty(candidate, deduped_concepts, career_info):
    """Flags suspicious/fabricated-looking profiles."""
    penalty = 0
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0)
    title = profile.get("current_title", "").lower()

    # Fraud signal 1: Near-zero experience claiming high-end vector infra expertise
    if yoe < 2 and "vector database" in deduped_concepts:
        penalty += 30

    # Fraud signal 2: ML engineer title with no verifiable code presence
    if "ml engineer" in title and signals.get("github_activity_score", -1) == -1:
        penalty += 15

    # Fraud signal 3: Sparse/incomplete profile
    if signals.get("profile_completeness_score", 0) < 40:
        penalty += 10

    # Fraud signal 4: Extreme job-hopping paired with claimed seniority
    if career_info.get("job_hopping_penalty", 0) >= 20 and \
            any(mod in title for mod in ("senior", "staff", "principal", "lead")):
        penalty += 10

    return penalty

# ==============================================================================
# 4. AGGREGATE SCORING & REASONING
# ==============================================================================

def candidate_score(candidate):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    skill_score, deduped_concepts = score_skills(candidate)
    career_info = analyze_career_history(candidate)

    score = (
        score_experience(profile)
        + score_title(profile)
        + skill_score
        + career_info["score"]
        + score_behavior(signals)
    )
    score -= honeypot_penalty(candidate, deduped_concepts, career_info)

    return round(score, 4), deduped_concepts, career_info


def build_reason(candidate, deduped_concepts, career_info):
    profile = candidate.get("profile", {})
    skills = [s["name"] for s in candidate.get("skills", []) if "name" in s][:4]

    concept_str = ", ".join(sorted(deduped_concepts)) if deduped_concepts else "general ML"
    production_note = "with production deployment experience" if career_info.get("production_experience") else ""
    tenure_note = f"avg tenure ~{career_info.get('avg_tenure_months', 0)} months"

    return (
        f"{profile.get('years_of_experience', 0)} years experience as "
        f"{profile.get('current_title', 'Unknown Title')}; "
        f"relevant skills include {', '.join(skills) if skills else 'none listed'}. "
        f"Core concept coverage: {concept_str}. "
        f"Career trajectory: {tenure_note} {production_note}.".strip()
    )

# ==============================================================================
# 5. PIPELINE ENTRY POINT
# ==============================================================================

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    candidates_evaluated = []

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue

            score, deduped_concepts, career_info = candidate_score(candidate)
            cid = candidate.get("candidate_id", "unknown")
            reason = build_reason(candidate, deduped_concepts, career_info)
            candidates_evaluated.append((score, cid, reason))

    # O(N log K) top-K selection instead of sorting the whole dataset.
    # Ties broken by candidate_id ascending.
    top100 = nlargest(
        100,
        candidates_evaluated,
        key=lambda x: (x[0], [-ord(c) for c in str(x[1])]),
    )

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (score, cid, reason) in enumerate(top100, start=1):
            writer.writerow([cid, rank, score, reason])

    print(f"Submission written successfully to {OUTPUT_FILE} ({len(top100)} candidates ranked)")


if __name__ == "__main__":
    main()