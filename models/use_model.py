import torch
import torch.nn as nn

class USE_Model(nn.Module):
    """
    Classification model built on top of Universal Sentence Encoder (USE) embeddings.

    Features:
    - Works directly on precomputed USE embeddings (no text encoder inside).
    - Optionally fuses USE representations with additional topological (TDA) features.
    - Supports both single-label (CrossEntropyLoss) and multi-label (BCEWithLogitsLoss) tasks.

    Args:
        use_dim (int): Dimension of the USE embedding (usually 512).
        num_classes (int): Number of output classes.
        multilabel (bool):
            True  → output raw logits (for BCEWithLogitsLoss).
            False → output log-probabilities (for CrossEntropyLoss).
        tda_dim (int, optional): Dimension of additional TDA features.

    Inputs:
        use_feats (Tensor): USE embeddings → [batch_size, use_dim].
        tda_feats (Tensor, optional): Extra TDA features → [batch_size, tda_dim].

    Outputs:
        Tensor → [batch_size, num_classes].
        - Raw logits (if multilabel=True)
        - Log-probabilities (if multilabel=False)
    """

    def __init__(self, use_dim, num_classes, multilabel=False, tda_dim=None):
        super().__init__()

        # Store architecture configuration
        self.tda_dim = tda_dim
        self.multilabel = multilabel

        # Common layers
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

        if tda_dim is None:
            # Simple feed-forward network on top of USE embeddings
            self.fc1 = nn.Linear(use_dim, 512)   # compress USE embedding
            self.fc2 = nn.Linear(512, 256)       # further dimensionality reduction
            self.fc3 = nn.Linear(256, num_classes)  # final classifier

        else:
            # Project USE and TDA features into a shared latent space (128-D each)
            self.use_proj = nn.Linear(use_dim, 128)
            self.tda_proj = nn.Linear(tda_dim, 128)

            # Learnable scalar α (after sigmoid) controlling USE–TDA fusion ratio
            self.alpha = nn.Parameter(torch.tensor(0.5))

            # Combine USE and fused representations (concatenated to 256-D)
            self.fc1 = nn.Linear(256, 128)
            self.fc3 = nn.Linear(128, num_classes)

        # ---- Output activation ----
        # - For multilabel: return logits (use BCEWithLogitsLoss)
        # - For single-label: apply log-softmax (use NLLLoss or CrossEntropyLoss)
        if not multilabel:
            self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, use_feats, tda_feats=None):
        """
        Forward pass through the model.
        """

        if self.tda_dim is None:
            # Pass USE embedding through 2-layer feed-forward network
            x = self.relu(self.fc1(use_feats))
            x = self.dropout(x)
            x = self.relu(self.fc2(x))
            x = self.dropout(x)
            x = self.fc3(x)
        else:
            # Project USE and TDA inputs to latent 128-D spaces
            use_out = self.relu(self.use_proj(use_feats))
            tda_out = self.relu(self.tda_proj(tda_feats))

            # Compute fusion coefficient α ∈ [0, 1]
            alpha = torch.sigmoid(self.alpha)

            # Weighted fusion: α * USE + (1 - α) * TDA
            fusion = alpha * use_out + (1 - alpha) * tda_out

            # Concatenate original USE and fused features → [batch, 256]
            x = torch.cat((use_out, fusion), dim=1)

            # Pass through small fully connected block
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc3(x)

        # Return logits (multilabel) or log-probabilities (single-label)
        return x if self.multilabel else self.softmax(x)
