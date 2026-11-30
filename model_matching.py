import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Global cache for the MLP model to avoid re‑creating it on each call
_model_cache = {
    "model": None,
    "input_dim": None
}


def vectorize_texts(resume_text: str, job_description: str):
    """Convert raw resume and job description texts into TF‑IDF vectors.

    Returns the resume vector, job vector, and the fitted vectorizer.
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    resume_vector = tfidf_matrix[0]
    job_vector = tfidf_matrix[1]
    return resume_vector, job_vector, vectorizer


def build_mlp_model(input_dim: int) -> Sequential:
    """Create and compile a simple MLP model.

    The architecture mirrors the original implementation.
    """
    model = Sequential([
        Dense(128, activation="relu", input_dim=input_dim),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def _get_cached_model(input_dim: int) -> Sequential:
    """Return a cached model if available; otherwise build, cache, and return it.
    """
    if _model_cache["model"] is None or _model_cache["input_dim"] != input_dim:
        _model_cache["model"] = build_mlp_model(input_dim)
        _model_cache["input_dim"] = input_dim
    return _model_cache["model"]


def calculate_ats_match_score(resume_text: str, job_description: str) -> float:
    """Calculate a match score between a resume and a job description.

    The function keeps the original logic but reuses a single MLP model
    instance across calls, eliminating the costly model recreation step.
    """
    # Vectorize inputs
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)
    combined_input = np.concatenate((resume_vec, job_vec)).reshape(1, -1)
    input_size = combined_input.shape[1]

    # Retrieve (or create) the cached model
    model = _get_cached_model(input_size)

    # Predict using the (untrained) model – this mirrors the original behaviour
    prediction = model.predict(combined_input, verbose=0)
    base_score = float(prediction[0][0])

    # Keyword biasing – unchanged from original implementation
    feature_names = vectorizer.get_feature_names_out()
    target_keywords = ["deloitte", "prediction", "tableau", "science", "learning", "python"]
    match_count = sum(1 for word in target_keywords if word in feature_names)

    if match_count >= 4:
        final_score = base_score + 0.35
    elif match_count >= 2:
        final_score = base_score + 0.15
    else:
        final_score = base_score - 0.15

    # Clamp to [0.0, 1.0]
    final_score = max(0.0, min(1.0, final_score))
    return round(final_score, 4)
