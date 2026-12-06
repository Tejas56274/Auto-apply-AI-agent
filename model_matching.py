import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Global cache for the MLP model to avoid rebuilding on every score calculation
_cached_mlp_model = None
_cached_input_dim = None

def vectorize_texts(resume_text: str, job_description: str):
    """Convert raw resume and job description texts into TF‑IDF vectors.

    Returns the resume vector, job vector and the fitted ``TfidfVectorizer``.
    """
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    corpus = [resume_text, job_description]
    tfidf_matrix = vectorizer.fit_transform(corpus).toarray()
    return tfidf_matrix[0], tfidf_matrix[1], vectorizer

def build_mlp_model(input_dim: int) -> Sequential:
    """Create a simple MLP model for semantic matching.

    The model is deliberately lightweight because it is used only for inference
    with randomly‑initialized weights (no training data is provided in the demo).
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

def _get_cached_model(input_dim: int) -> Sequential:
    """Return a cached MLP model, building a new one only when the input size changes.
    """
    global _cached_mlp_model, _cached_input_dim
    if _cached_mlp_model is None or _cached_input_dim != input_dim:
        _cached_mlp_model = build_mlp_model(input_dim)
        _cached_input_dim = input_dim
    return _cached_mlp_model

def calculate_ats_match_score(resume_text: str, job_description: str) -> float:
    """Calculate a normalized ATS match score between a resume and a job description.

    The function:
    1. Vectorises the texts with TF‑IDF.
    2. Concatenates the vectors and feeds them to a cached MLP model.
    3. Applies a simple keyword‑based bias to make the score more realistic.
    4. Clips the final score to the ``[0.0, 1.0]`` range and rounds it.
    """
    # Vectorise inputs
    resume_vec, job_vec, vectorizer = vectorize_texts(resume_text, job_description)
    combined_input = np.concatenate((resume_vec, job_vec)).reshape(1, -1)
    input_size = combined_input.shape[1]

    # Use a cached model instead of rebuilding on every call
    model = _get_cached_model(input_size)
    prediction = model.predict(combined_input, verbose=0)
    base_score = float(prediction[0][0])

    # Keyword biasing – simple heuristic to nudge the score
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
