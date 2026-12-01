import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def vectorize_texts(resume_text, job_description):
    """
    Converts raw text profiles into mathematical high-dimensional vectors using TF-IDF.
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    
    resume_vector = tfidf_matrix[0]
    job_vector = tfidf_matrix[1]
    
    return resume_vector, job_vector, vectorizer

def calculate_ats_match_score(resume_text, job_description):
    """
    Computes a deterministic ATS match score using cosine similarity between TF‑IDF vectors.
    A small keyword‑based bias is applied to reflect domain relevance, then the score is
    clamped to the [0.0, 1.0] range.
    """
    # Vectorize the texts
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)
    
    # Base similarity score (0.0 – 1.0)
    base_score = float(cosine_similarity([resume_vec], [job_vec])[0][0])
    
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
