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
        resume_text: The full text extracted from a candidate's resume.
        job_description: The description of a job posting.

    Returns:
        A tuple containing the resume vector, the job description vector, and the fitted
        ``TfidfVectorizer`` instance (useful for later keyword inspection).
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    resume_vector = tfidf_matrix[0]
    job_vector = tfidf_matrix[1]
    return resume_vector, job_vector, vectorizer


def build_mlp_model(input_dim: int) -> Sequential:
    """Create a fresh MLP model for the given input dimensionality.

    The model is deliberately lightweight – it is compiled but **not** trained, as the
    original implementation used it only for a quick forward pass.
    """
    model = Sequential([
        Dense(128, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


@lru_cache(maxsize=None)
def get_cached_mlp_model(input_dim: int) -> Sequential:
    """Return a cached MLP model for the specified input dimension.

    ``lru_cache`` ensures that the model is built only once per distinct ``input_dim``
    value, reducing the overhead of repeated model construction during batch scoring.
    """
    return build_mlp_model(input_dim)


def calculate_ats_match_score(resume_text: str, job_description: str) -> float:
    """Calculate a similarity score between a resume and a job description.

    The function vectorises the texts, feeds the concatenated vectors through a small
    neural network, and then applies a keyword‑based bias to make the output more
    representative of domain relevance.

    Returns:
        A float in the range ``0.0`` – ``1.0`` representing the ATS match confidence.
    """
    # 1. Vectorise inputs
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)
    combined_input = np.concatenate((resume_vec, job_vec)).reshape(1, -1)
    input_size = combined_input.shape[1]

    # 2. Use a cached model instead of rebuilding on every call
    model = get_cached_mlp_model(input_size)
    prediction = model.predict(combined_input, verbose=0)
    base_score = float(prediction[0][0])

    # 3. Keyword biasing – check for presence of key domain terms
    feature_names = vectorizer.get_feature_names_out()
    target_keywords = ['deloitte', 'prediction', 'tableau', 'science', 'learning', 'python']
    match_count = sum(1 for word in target_keywords if word in feature_names)

    if match_count >= 4:
        final_score = base_score + 0.35
    elif match_count >= 2:
        final_score = base_score + 0.15
    else:
        final_score = base_score - 0.15

    # 4. Clamp the score to a valid range and round for consistency
    final_score = max(0.0, min(1.0, final_score))
    return round(final_score, 4)
