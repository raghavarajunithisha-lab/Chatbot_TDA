"""
Config for Universal Sentence Encoder pipeline
"""

MODEL_TYPE = "USE"  # Which model to use: "USE" | "BERT" | "DPR"

# USE model from TensorFlow Hub
MODEL_NAME = "https://tfhub.dev/google/universal-sentence-encoder/4"

# ------------------ DATA SETTINGS ------------------
# data is inside project/data/
CSV_PATH = "data/preprocessed_Mental_Health_Combined.csv"

# Column names in your CSV
# Make sure these match exactly the header names in your file
TEXT_COLUMN = "statement"  # column containing the text input
LABEL_COLUMN = "status" # column containing the target labels
# ---------------------------------------------------

BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 1e-3

# Feature toggles
TDA = True            # whether to compute additional TDA features
MULTILABEL = False    # set to True if your dataset has multiple labels per text
FASTTEXT_DIM = 100
PCA_DIM = 400
USE_DIM = 512         # embedding size for USE
MAX_SEQ_LEN = None    # not used for USE
