import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler

from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

# Optional imports
import tensorflow_hub as hub
import tensorflow as tf
from transformers import AutoTokenizer, AutoModel, DPRContextEncoderTokenizer, DPRContextEncoder

from .tda_utils import compute_tda_features


# -------------------------------------------------------------------------
# Helper: Encode labels
# -------------------------------------------------------------------------
def _binarize_labels(df, label_col, multilabel):
    """
    Args:
        df (pd.DataFrame): Dataset with text and label columns.
        label_col (str): Column name for labels.
        multilabel (bool): Whether task is multi-label.

    Returns:
        labels_tensor (torch.Tensor): Encoded labels.
        num_classes (int): Number of unique classes.
        classes (list): Class names.
    """
    if multilabel:
        # Expect comma-separated labels (e.g., "happy, excited")
        if not any(df[label_col].astype(str).str.contains(",")):
            raise ValueError("MULTILABEL=True but dataset has only single labels.")

        # Split label strings into lists
        df[label_col] = df[label_col].astype(str).apply(lambda x: [t.strip() for t in x.split(",")])
        # One-hot encode labels
        mlb = MultiLabelBinarizer()
        labels = mlb.fit_transform(df[label_col])
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        return labels_tensor, len(mlb.classes_), mlb.classes_

    else:
        # Expect single label per sample
        if any(df[label_col].astype(str).str.contains(",")):
            raise ValueError("MULTILABEL=False but dataset contains multiple labels.")

        # Encode labels as integers
        le = LabelEncoder()
        df[label_col] = le.fit_transform(df[label_col].astype(str))
        labels = df[label_col].tolist()
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        return labels_tensor, len(le.classes_), le.classes_


# -------------------------------------------------------------------------
# USE Pipeline
# -------------------------------------------------------------------------
def prepare_use(cfg):
    """
    Args:
        cfg: Config object with dataset and model parameters.

    Returns:
        loader (DataLoader), num_classes (int), tda_dim (int or None), classes (list)
    """
    # Load and clean dataset
    df = pd.read_csv(cfg.CSV_PATH)
    df = df.dropna(subset=[cfg.TEXT_COLUMN, cfg.LABEL_COLUMN])

    # Encode labels
    labels_tensor, num_classes, classes = _binarize_labels(df, cfg.LABEL_COLUMN, cfg.MULTILABEL)
    texts = df[cfg.TEXT_COLUMN].astype(str).tolist()

    # Load pre-trained USE model from TensorFlow Hub
    print("Loading Universal Sentence Encoder...")
    use_model = hub.load(cfg.MODEL_NAME)

    # Compute USE embeddings in batches
    def get_use_embeddings(sentences, batch_size=64):
        embeddings = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            emb = use_model(batch)
            embeddings.append(emb.numpy())
        return np.vstack(embeddings)

    print("Generating USE embeddings...")
    use_embeddings = get_use_embeddings(texts)
    use_tensor = torch.tensor(use_embeddings, dtype=torch.float32)

    # Optionally compute TDA features
    if cfg.TDA:
        print("Computing TDA features...")
        tda_features = compute_tda_features(texts, fasttext_dim=cfg.FASTTEXT_DIM, pca_dim=cfg.PCA_DIM)
        tda_tensor = torch.tensor(tda_features, dtype=torch.float32)
        dataset = TensorDataset(use_tensor, tda_tensor, labels_tensor)
        tda_dim = tda_tensor.shape[1]
    else:
        dataset = TensorDataset(use_tensor, labels_tensor)
        tda_dim = None

    # Create DataLoader
    loader = DataLoader(dataset, sampler=RandomSampler(dataset), batch_size=cfg.BATCH_SIZE)
    return loader, num_classes, tda_dim, classes


# -------------------------------------------------------------------------
# BERT Pipeline
# -------------------------------------------------------------------------
def prepare_bert(cfg):
    """
    Args:
        cfg: Config object with model and dataset parameters.

    Returns:
        loader (DataLoader), num_classes (int), tda_dim (int or None),
        classes (list), bert (AutoModel), tokenizer (AutoTokenizer)
    """
    # Load and clean dataset
    df = pd.read_csv(cfg.CSV_PATH)
    df = df.dropna(subset=[cfg.TEXT_COLUMN, cfg.LABEL_COLUMN])

    # Encode labels
    labels_tensor, num_classes, classes = _binarize_labels(df, cfg.LABEL_COLUMN, cfg.MULTILABEL)
    texts = df[cfg.TEXT_COLUMN].astype(str).tolist()

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)
    bert = AutoModel.from_pretrained(cfg.MODEL_NAME)

    # Tokenize texts
    tokens = tokenizer(
        texts,
        max_length=cfg.MAX_SEQ_LEN,
        padding=True,
        truncation=True,
        return_token_type_ids=False,
        return_tensors="pt"
    )

    input_ids = tokens["input_ids"]
    attention_mask = tokens["attention_mask"]

    # Optionally compute TDA features
    if cfg.TDA:
        print("Computing TDA features for BERT pipeline...")
        tda_features = compute_tda_features(texts, fasttext_dim=cfg.FASTTEXT_DIM, pca_dim=cfg.PCA_DIM)
        tda_tensor = torch.tensor(tda_features, dtype=torch.float32)
        dataset = TensorDataset(input_ids, attention_mask, tda_tensor, labels_tensor)
        tda_dim = tda_tensor.shape[1]
    else:
        dataset = TensorDataset(input_ids, attention_mask, labels_tensor)
        tda_dim = None

    # Create DataLoader
    loader = DataLoader(dataset, sampler=RandomSampler(dataset), batch_size=cfg.BATCH_SIZE)
    return loader, num_classes, tda_dim, classes, bert, tokenizer


# -------------------------------------------------------------------------
# DPR Pipeline
# -------------------------------------------------------------------------
def prepare_dpr(cfg):
    """
    Args:
        cfg: Config object with model and dataset parameters.

    Returns:
        loader (DataLoader), num_classes (int), tda_dim (int or None),
        classes (list), dpr (DPRContextEncoder), tokenizer (DPRContextEncoderTokenizer)
    """
    # Load and clean dataset
    df = pd.read_csv(cfg.CSV_PATH)
    df = df.dropna(subset=[cfg.TEXT_COLUMN, cfg.LABEL_COLUMN])

    # Encode labels
    labels_tensor, num_classes, classes = _binarize_labels(df, cfg.LABEL_COLUMN, cfg.MULTILABEL)
    texts = df[cfg.TEXT_COLUMN].astype(str).tolist()

    # Load DPR model and tokenizer
    tokenizer = DPRContextEncoderTokenizer.from_pretrained(cfg.MODEL_NAME)
    dpr = DPRContextEncoder.from_pretrained(cfg.MODEL_NAME)

    # Tokenize texts
    tokens = tokenizer(
        texts,
        max_length=cfg.MAX_SEQ_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = tokens["input_ids"]
    attention_mask = tokens["attention_mask"]

    # Optionally compute TDA features
    if cfg.TDA:
        print("Computing TDA features for DPR pipeline...")
        tda_features = compute_tda_features(texts, fasttext_dim=cfg.FASTTEXT_DIM, pca_dim=cfg.PCA_DIM)
        tda_tensor = torch.tensor(tda_features, dtype=torch.float32)
        dataset = TensorDataset(input_ids, attention_mask, tda_tensor, labels_tensor)
        tda_dim = tda_tensor.shape[1]
    else:
        dataset = TensorDataset(input_ids, attention_mask, labels_tensor)
        tda_dim = None

    # Create DataLoader
    loader = DataLoader(dataset, sampler=RandomSampler(dataset), batch_size=cfg.BATCH_SIZE)
    return loader, num_classes, tda_dim, classes, dpr, tokenizer
