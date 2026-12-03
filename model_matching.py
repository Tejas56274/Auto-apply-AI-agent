import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def vectorize_texts(resume_text: str, job_description: str):
    """Convert raw resume and job description texts into TF‑IDF vectors.

    Args:
        resume_text: The full text extracted from the candidate's resume.
        job_description: The job posting description.

    Returns:
        A tuple containing the resume vector, the job description vector, and the fitted TfidfVectorizer.
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    resume_vector = tfidf_matrix[0]
    job_vector = tfidf_matrix[1]
    return resume_vector, job_vector, vectorizer


def calculate_ats_match_score(resume_text: str, job_description: str) -> float:
    """Calculate a deterministic ATS match score between a resume and a job description.

    The function now uses cosine similarity on TF‑IDF vectors instead of building an
    untrained neural network on each call. A small bias based on the presence of
    domain‑specific keywords is still applied to emulate the original behaviour.

    Args:
        resume_text: Extracted text from the candidate's resume.
        job_description: Text of the job posting.

    Returns:
        A float score in the range ``0.0`` – ``1.0`` rounded to four decimal places.
    """
    # Vectorize the inputs
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)

    # Base similarity using cosine distance (0.0 – 1.0)
    base_score = float(cosine_similarity([resume_vec], [job_vec])[0][0])

    # Keyword bias – same logic as original implementation
    feature_names = vectorizer.get_feature_names_out()
    target_keywords = ["deloitte", "prediction", "tableau", "science", "learning", "python"]
    match_count = sum(1 for word in target_keywords if word in feature_names)

    if match_count >= 4:
        final_score = base_score + 0.35
    elif match_count >= 2:
        final_score = base_score + 0.15
    else:
        final_score = base_score - 0.15

    # Clamp the result to the valid range
    final_score = max(0.0, min(1.0, final_score))
    return round(final_score, 4)
