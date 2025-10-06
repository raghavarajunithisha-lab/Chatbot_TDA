"""
Main script to run any of the three pipelines (USE, BERT, DPR).
Switch pipelines by editing the import here to the desired config module.
"""

import torch

# =============================================
# Choose Config: import one of these
# =============================================
# from configs import config_use as cfg
from configs import config_bert as cfg
# from configs import config_dpr as cfg
# =============================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# =============================================
# Data Loaders
# =============================================
from utils.data_loader import prepare_use, prepare_bert, prepare_dpr
import torch
import torch.nn as nn
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from utils.metrics import multilabel_metrics


# =============================================
# Loss Function Builder
# =============================================
def _get_loss_fn(multilabel, labels_all, device=None):
    """Return appropriate loss function and ensure label dtype match instructions."""
    if multilabel:
        return nn.BCEWithLogitsLoss()
    else:
        # class weights (balanced)
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(labels_all)
        class_wts = compute_class_weight(class_weight='balanced', classes=classes, y=labels_all)
        weights = torch.tensor(class_wts, dtype=torch.float).to(device) if device is not None else torch.tensor(class_wts, dtype=torch.float)
        # Use CrossEntropyLoss and expect raw logits
        return nn.CrossEntropyLoss(weight=weights)
    
def _tuple_to_metrics(result_tuple, multilabel):
    """
    Convert the known tuple shapes returned by train_epoch into a consistent dict.
    Expected shapes:
      - multilabel: (loss, f1_micro, f1_macro, precision, recall, auc)
      - single-label: (loss, accuracy)
    """
    if isinstance(result_tuple, dict):
        return result_tuple
    if not isinstance(result_tuple, tuple):
        raise ValueError("train_epoch returned unexpected type: %s" % type(result_tuple))
    if multilabel:
        loss, f1_micro, f1_macro, precision, recall, auc = result_tuple
        return {
            "loss": float(loss),
            "f1_micro": float(f1_micro),
            "f1_macro": float(f1_macro),
            "precision": float(precision),
            "recall": float(recall),
            "auc": float(auc),
        }
    else:
        loss, acc = result_tuple
        return {"loss": float(loss), "acc": float(acc)}

def train_loop(model, train_loader, cfg, device, train_epoch, multilabel=False, tda=False):
    """
    Generic training loop wrapper.
    - train_epoch: function that runs one epoch and returns either:
        * tuple (loss, acc) or (loss, f1_micro, f1_macro, precision, recall, auc)
        * or a dict with metrics (backwards-compatible)
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)

    # Precompute loss function with dataset-wide class weights if needed
    if multilabel:
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        try:
            labels_all = train_loader.dataset.tensors[-1].cpu().numpy()
        except Exception:
            # fallback: concatenate labels from batches
            labels_all = np.concatenate([b[-1].cpu().numpy() for b in train_loader], axis=0)
        loss_fn = _get_loss_fn(multilabel, labels_all, device=device)

    # run epochs
    for epoch in range(cfg.EPOCHS):
        result = train_epoch(model, train_loader, optimizer, loss_fn, device, multilabel, tda)
        # normalize to dict
        metrics = _tuple_to_metrics(result, multilabel)

        scheduler.step()

        # Print results
        if multilabel:
            print(
                f"Epoch {epoch+1}/{cfg.EPOCHS} | "
                f"Loss: {metrics['loss']:.4f} | "
                f"F1-micro: {metrics['f1_micro']:.4f} | "
                f"F1-macro: {metrics['f1_macro']:.4f} | "
                f"Precision: {metrics['precision']:.4f} | "
                f"Recall: {metrics['recall']:.4f} | "
                f"ROC-AUC: {metrics['auc']:.4f}"
            )
        else:
            print(
                f"Epoch {epoch+1}/{cfg.EPOCHS} | "
                f"Loss: {metrics['loss']:.4f} | "
                f"Acc: {metrics['acc']:.4f}"
            )

# =============================================
# Training Setup
# =============================================
if cfg.MODEL_TYPE == "USE":
    # Load data
    train_loader, num_classes, tda_dim, classes = prepare_use(cfg)

    # Load model
    from models.use_model import USE_Model
    model = USE_Model(
        use_dim=cfg.USE_DIM,
        num_classes=num_classes,
        multilabel=cfg.MULTILABEL,
        tda_dim=tda_dim
    ).to(device)

    # Import the correct train function
    from training.train_use import train_epoch

    # Run training
    train_loop(model, train_loader, cfg, device, train_epoch, multilabel=cfg.MULTILABEL, tda=cfg.TDA)


elif cfg.MODEL_TYPE == "BERT":
    # Load data
    train_loader, num_classes, tda_dim, classes, bert, tokenizer = prepare_bert(cfg)

    # Load model
    from models.bert_model import BERT_Arch
    model = BERT_Arch(
        bert_model=bert,
        num_classes=num_classes,
        tda_dim=tda_dim,
        use_tda=cfg.TDA,
        multilabel=cfg.MULTILABEL
    ).to(device)

    # (Optional) freeze base encoder
    for param in model.bert.parameters():
        param.requires_grad = False

    # Import the correct train function
    from training.train_bert import train_epoch

    # Run training
    train_loop(model, train_loader, cfg, device, train_epoch, multilabel=cfg.MULTILABEL, tda=cfg.TDA)


elif cfg.MODEL_TYPE == "DPR":
    # Load data
    train_loader, num_classes, tda_dim, classes, dpr, tokenizer = prepare_dpr(cfg)

    # Load model
    from models.dpr_model import DPR_Arch
    model = DPR_Arch(
        dpr_model=dpr,
        num_classes=num_classes,
        tda_dim=tda_dim,
        use_tda=cfg.TDA,
        multilabel=cfg.MULTILABEL
    ).to(device)

    # (Optional) freeze base encoder
    for param in model.dpr.parameters():
        param.requires_grad = False

    from training.train_dpr import train_epoch

    # Run training
    train_loop(model, train_loader, cfg, device, train_epoch, multilabel=cfg.MULTILABEL, tda=cfg.TDA)


else:
    raise ValueError(f"Unsupported MODEL_TYPE {cfg.MODEL_TYPE}")
