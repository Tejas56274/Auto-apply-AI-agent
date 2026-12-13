import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize_texts(resume_text, job_description):
    """Convert raw text profiles into TF‑IDF vectors.

    Returns the resume vector, job vector, and the fitted vectorizer.
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    return tfidf_matrix[0], tfidf_matrix[1], vectorizer

def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two 1‑D numpy arrays.

    Returns a float in the range [0, 1].
    """
    if np.linalg.norm(vec_a) == 0 or np.linalg.norm(vec_b) == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))

def calculate_ats_match_score(resume_text, job_description):
    """Calculate a match score between a resume and a job description.

    The score is based on cosine similarity of TF‑IDF vectors with an optional
    keyword bias to favour domain‑specific terms. The result is bounded between
    0.0 and 1.0 and rounded to four decimal places.
    """
    # Vectorize the texts
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)

    # Base similarity score (0‑1)
    base_score = cosine_similarity(resume_vec, job_vec)

    # Keyword bias – same logic as original implementation
    feature_names = vectorizer.get_feature_names_out()
    target_keywords = ['deloitte', 'prediction', 'tableau', 'science', 'learning', 'python']
    match_count = sum(1 for word in target_keywords if word in feature_names)

    if match_count >= 4:
        final_score = base_score + 0.35
    elif match_count >= 2:
        final_score = base_score + 0.15
    else:
        final_score = base_score - 0.15

    # Ensure the score stays within valid bounds
    final_score = max(0.0, min(1.0, final_score))
    return round(final_score, 4)
