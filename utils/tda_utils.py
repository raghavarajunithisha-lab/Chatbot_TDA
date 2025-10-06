"""
TDA utilities for building persistence diagrams from sentence-level word vectors.

This module provides:
- sentence_diagram(...) → Extract persistence diagram from one sentence.
- compute_tda_features(...) → Compute TDA features for a dataset of texts.

The pipeline:
1. Train a small FastText embedding model on input texts.
2. For each sentence, build a persistence diagram using Gudhi's RipsComplex.
3. Transform diagrams into fixed-size vector representations (landscapes).
4. Apply PCA and StandardScaler to obtain compact TDA features.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from gudhi.representations import DiagramSelector, DiagramScaler, Clamping, Landscape
import gudhi
from gensim.models import FastText
import nltk
from nltk.tokenize import word_tokenize
from scipy.spatial.distance import pdist

# Ensure NLTK tokenizer is available
nltk.download("punkt", quiet=True)


# -------------------------------------------------------------------------
# Sentence-level persistence diagram
# -------------------------------------------------------------------------
def sentence_diagram(sentence, model, vector_size=100, quantile=0.9):
    """
    Compute a persistence diagram for a single sentence.

    Args:
        sentence (str): Input text string (one sentence).
        model (FastText): Pretrained FastText model for word embeddings.
        vector_size (int): Dimensionality of FastText embeddings.
        quantile (float): Quantile used to set max edge length in Rips complex.

    Returns:
        diag (np.ndarray):
            - Array of shape (n_points, 2), containing (birth, death) pairs.
            - Returns empty array if no valid embeddings are found.
    """
    # Collect embeddings for words that exist in FastText vocab
    words = sentence.split()
    embeddings = [model.wv[w] for w in words if w in model.wv]

    # Handle edge cases
    if len(embeddings) == 1:  # Single word → duplicate with zeros
        embeddings.append(np.zeros(vector_size))
    if not embeddings:        # No valid tokens
        return np.zeros((0, 2))

    embeddings = np.array(embeddings)

    # Estimate maximum edge length based on pairwise distances
    if embeddings.shape[0] > 1:
        dists = pdist(embeddings)
        max_edge_length = np.quantile(dists, quantile) if dists.size > 0 else 0.1
    else:
        max_edge_length = 0.1

    # Build Rips complex and compute persistence
    rips = gudhi.RipsComplex(points=embeddings, max_edge_length=max_edge_length)
    st = rips.create_simplex_tree(max_dimension=2)
    diag = st.persistence(homology_coeff_field=2, min_persistence=-1)

    # Return only the birth-death pairs
    return np.array([p[1] for p in diag])


# -------------------------------------------------------------------------
# Compute TDA features for dataset
# -------------------------------------------------------------------------
def compute_tda_features(texts, fasttext_dim=100, pca_dim=100, resolution=200):
    """
    Compute TDA-based features for a collection of texts.

    Pipeline:
    - Train a FastText model on the dataset.
    - For each sentence, compute its persistence diagram.
    - Transform diagrams into landscapes (Gudhi).
    - Apply PCA for dimensionality reduction.
    - Standardize features with StandardScaler.

    Args:
        texts (list[str]): List of input text samples.
        fasttext_dim (int): Dimensionality of FastText embeddings.
        pca_dim (int): Target dimensionality after PCA.
        resolution (int): Resolution of landscape representation.

    Returns:
        tda_scaled (np.ndarray):
            - Array of shape (n_samples, pca_dim).
            - Each row is the TDA feature vector of a sentence.
    """
    # Train a temporary FastText embedding model
    tokenized = [word_tokenize(t) for t in texts]
    ft = FastText(sentences=tokenized, vector_size=fasttext_dim, window=5, min_count=1, workers=4)

    # Extract persistence diagrams for all sentences
    diagrams = [sentence_diagram(s, ft, vector_size=fasttext_dim) for s in texts]

    # Gudhi transformations: filter → scale → clamp → landscape
    proc1 = DiagramSelector(use=True, point_type="finite")
    proc2 = DiagramScaler(use=True, scalers=[([0, 1], StandardScaler())])
    proc3 = DiagramScaler(use=True, scalers=[([1], Clamping(maximum=0.9))])
    LS = Landscape(resolution=resolution)

    tda_vectors = []
    for diag in diagrams:
        D1 = proc3(proc2(proc1(diag)))
        L = LS(D1)  # Convert diagram to landscape
        tda_vectors.append(L)

    # Convert list → numpy array
    tda_features = np.array(tda_vectors)

    # Handle single-sample case
    if tda_features.ndim == 1:
        tda_features = tda_features.reshape(1, -1)

    # PCA for dimensionality reduction
    pca = PCA(n_components=min(pca_dim, tda_features.shape[1]))
    tda_pca = pca.fit_transform(tda_features)

    # Standard scaling
    scaler = StandardScaler()
    tda_scaled = scaler.fit_transform(tda_pca)

    return tda_scaled
