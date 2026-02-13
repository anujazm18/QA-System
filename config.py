"""
Configuration settings for the QA system.
"""

# Model Configuration
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 384
STRIDE = 128

# Training Configuration
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# Evaluation Configuration
EVAL_BATCH_SIZE = 32
MAX_ANSWER_LENGTH = 30

# Device Configuration
USE_GPU = True
DEVICE = "cuda" if USE_GPU else "cpu"

# Paths
OUTPUT_DIR = "./outputs"
MODELS_DIR = "./models"
PLOTS_DIR = "./plots"
LOGS_DIR = "./logs"

# API Configuration
API_HOST = "0.0.0.0"
API_PORT = 5000
API_DEBUG = False

# Data Configuration
DATASET_NAME = "squad"
DATASET_SPLIT = "train"
TRAIN_SPLIT_SIZE = 0.8

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Dataset splits
SMALL_DATASET = "train[:5%]"
MEDIUM_DATASET = "train[:25%]"
FULL_DATASET = "train"
