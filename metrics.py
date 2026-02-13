"""
Evaluation metrics for QA tasks (F1 and EM scores).
"""

import string
import re
from typing import List, Dict, Tuple
from collections import Counter
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def normalize_answer(s: str) -> str:
    """Normalize answer string for evaluation."""
    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> float:
    """
    Compute F1 score between prediction and ground truth.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        F1 score (0-1)
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1


def exact_match_score(prediction: str, ground_truth: str) -> int:
    """
    Check if prediction exactly matches ground truth.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        1 if exact match, 0 otherwise
    """
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]) -> float:
    """
    Calculate metric against multiple ground truth references.
    
    Args:
        metric_fn: Scoring function
        prediction: Predicted answer
        ground_truths: List of ground truth answers
        
    Returns:
        Maximum score over all ground truths
    """
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)


class QAEvaluator:
    """Evaluate QA model predictions."""
    
    def __init__(self):
        self.results = []
    
    def evaluate_predictions(self, predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
        """
        Evaluate predictions against references.
        
        Args:
            predictions: List of predicted answers
            references: List of lists of reference answers
            
        Returns:
            Dictionary with F1 and EM scores
        """
        assert len(predictions) == len(references)
        
        f1_scores = []
        em_scores = []
        
        for prediction, ground_truths in zip(predictions, references):
            f1 = metric_max_over_ground_truths(f1_score, prediction, ground_truths)
            em = metric_max_over_ground_truths(exact_match_score, prediction, ground_truths)
            
            f1_scores.append(f1)
            em_scores.append(em)
        
        average_f1 = np.mean(f1_scores)
        average_em = np.mean(em_scores)
        
        result = {
            'F1': average_f1,
            'EM': average_em,
            'scores': {
                'f1_scores': f1_scores,
                'em_scores': em_scores
            }
        }
        
        self.results.append(result)
        return result
    
    def print_results(self, result: Dict[str, float]):
        """Print evaluation results."""
        logger.info(f"F1 Score: {result['F1']:.4f}")
        logger.info(f"EM Score: {result['EM']:.4f}")


def evaluate_on_dataset(model, tokenizer, dataset, device, batch_size: int = 32) -> Dict[str, float]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: QA model
        tokenizer: Tokenizer
        dataset: Validation dataset
        device: torch device
        batch_size: Batch size
        
    Returns:
        Dictionary of metrics
    """
    model.eval()
    all_predictions = []
    all_references = []
    
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:i+batch_size]
        
        with torch.no_grad():
            inputs = {
                'input_ids': torch.tensor(batch['input_ids']).to(device),
                'attention_mask': torch.tensor(batch['attention_mask']).to(device),
                'token_type_ids': torch.tensor(batch['token_type_ids']).to(device)
            }
            
            outputs = model(**inputs)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits
            
            # Get top predictions
            for j in range(len(batch['input_ids'])):
                start_idx = torch.argmax(start_logits[j])
                end_idx = torch.argmax(end_logits[j])
                
                if end_idx < start_idx:
                    end_idx = start_idx
                
                predicted_tokens = batch['input_ids'][j][start_idx:end_idx+1]
                prediction = tokenizer.decode(predicted_tokens)
                all_predictions.append(prediction)
                
                # Get reference from batch metadata
                if 'reference_answers' in batch:
                    all_references.append(batch['reference_answers'][j])
    
    evaluator = QAEvaluator()
    return evaluator.evaluate_predictions(all_predictions, all_references)


# Import torch locally to avoid issues
import torch
