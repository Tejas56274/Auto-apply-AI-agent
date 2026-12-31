import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from functools import lru_cache
from typing import Tuple, List


def vectorize_texts(resume_text: str, job_description: str) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """Convert raw resume and job description strings into TF‑IDF vectors.

    Args:
        resume_text: The full text extracted from the candidate's resume.
        job_description: The description of a job posting.

    Returns:
        A tuple containing the resume vector, the job description vector, and the fitted
        ``TfidfVectorizer`` instance (useful for later keyword inspection).
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    return tfidf_matrix[0], tfidf_matrix[1], vectorizer


@lru_cache(maxsize=32)
def _build_mlp_model(input_dim: int) -> Sequential:
    """Create (or retrieve from cache) a simple MLP model for the given input dimension.

    The model architecture is unchanged from the original implementation, but caching
    prevents the costly recreation of identical layers on every score calculation.
    """
    model = Sequential([
        Dense(128, activation="relu", input_dim=input_dim),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def calculate_ats_match_score(resume_text: str, job_description: str) -> float:
    """Calculate a normalized ATS match score between a resume and a job description.

    The function vectorises the texts, concatenates the vectors, feeds them through a
    lightweight MLP, and then applies a domain‑specific bias based on the presence of
    key technical terms. The final score is clamped to the ``[0.0, 1.0]`` range and
    rounded to four decimal places.
    """
    # Vectorise inputs
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)
    combined_input = np.concatenate((resume_vec, job_vec)).reshape(1, -1)
    input_size = combined_input.shape[1]

    # Retrieve (or build) the model – cached for identical input dimensions
    model = _build_mlp_model(input_size)
    prediction = model.predict(combined_input, verbose=0)
    base_score = float(prediction[0][0])

    # Keyword‑based biasing
    feature_names = vectorizer.get_feature_names_out()
    target_keywords: List[str] = ["deloitte", "prediction", "tableau", "science", "learning", "python"]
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
