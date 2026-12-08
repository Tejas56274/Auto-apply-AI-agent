import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from typing import Tuple

# Global cache for the compiled MLP model to avoid re‑creation on each call
_mlp_model: Sequential | None = None


def vectorize_texts(resume_text: str, job_description: str) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """Convert the resume and job description into TF‑IDF vectors.

    Args:
        resume_text: Raw text extracted from the candidate's resume.
        job_description: Raw text of the job posting.

    Returns:
        A tuple containing the resume vector, the job description vector, and the fitted ``TfidfVectorizer``.
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    return tfidf_matrix[0], tfidf_matrix[1], vectorizer


def build_mlp_model(input_dim: int) -> Sequential:
    """Create and compile a simple MLP model for semantic matching.

    The model architecture is lightweight and suitable for on‑the‑fly inference.
    It is compiled with the Adam optimizer and binary cross‑entropy loss.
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


def _get_cached_model(input_dim: int) -> Sequential:
    """Return a cached MLP model, building it only once.

    The model is *not* trained – it serves as a deterministic placeholder for the demo.
    Caching prevents the overhead of re‑instantiating the network on every score calculation.
    """
    global _mlp_model
    if _mlp_model is None:
        _mlp_model = build_mlp_model(input_dim)
    return _mlp_model


def calculate_ats_match_score(resume_text: str, job_description: str) -> float:
    """Calculate a normalized ATS match score between a resume and a job description.

    The function vectorises the texts, feeds the concatenated vectors through a cached MLP,
    and then applies a simple keyword‑bias to make the output more realistic for demo purposes.

    Returns:
        A float in the range ``0.0`` – ``1.0`` representing the match confidence.
    """
    # 1. Vectorise inputs
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)
    combined_input = np.concatenate((resume_vec, job_vec)).reshape(1, -1)
    input_size = combined_input.shape[1]

    # 2. Use cached model for inference
    model = _get_cached_model(input_size)
    prediction = model.predict(combined_input, verbose=0)
    base_score = float(prediction[0][0])

    # 3. Keyword biasing – simple heuristic to shift the sigmoid output
    feature_names = vectorizer.get_feature_names_out()
    target_keywords = ["deloitte", "prediction", "tableau", "science", "learning", "python"]
    match_count = sum(1 for word in target_keywords if word in feature_names)

    if match_count >= 4:
        final_score = base_score + 0.35
    elif match_count >= 2:
        final_score = base_score + 0.15
    else:
        final_score = base_score - 0.15

    # 4. Clamp to valid range
    final_score = max(0.0, min(1.0, final_score))
    return round(final_score, 4)
