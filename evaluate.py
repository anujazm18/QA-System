"""
Evaluate QA model and generate metrics/plots.
"""

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from datasets import Dataset
from typing import Dict, List, Tuple
import numpy as np
import json
import logging
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from metrics import QAEvaluator, f1_score, exact_match_score, metric_max_over_ground_truths

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QAEvaluationPipeline:
    """Pipeline for evaluating QA models."""
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize evaluation pipeline.
        
        Args:
            model_path: Path to fine-tuned model
            device: Device to use
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        logger.info(f"Model loaded from {model_path} on device {self.device}")
    
    def extract_answer(
        self,
        context: str,
        question: str,
        max_answer_length: int = 30
    ) -> str:
        """
        Extract answer from context given a question.
        
        Args:
            context: Context paragraph
            question: Question
            max_answer_length: Maximum answer length
            
        Returns:
            Extracted answer string
        """
        inputs = self.tokenizer(
            question,
            context,
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
            max_length=384,
            stride=128,
            return_overflowing_tokens=True,
            return_offsets_mapping=True
        )
        
        input_ids = inputs["input_ids"].to(self.device)
        offsets = inputs["offset_mapping"][0].cpu().numpy()
        
        with torch.no_grad():
            outputs = self.model(input_ids)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits
        
        start_idx = torch.argmax(start_logits)
        end_idx = torch.argmax(end_logits)
        
        if end_idx < start_idx:
            end_idx = start_idx
        
        start_idx = start_idx.item()
        end_idx = end_idx.item()
        
        # Ensure end_idx doesn't exceed max_answer_length
        if end_idx - start_idx > max_answer_length:
            end_idx = start_idx + max_answer_length
        
        # Extract answer from offsets
        start_char = offsets[start_idx][0] if start_idx < len(offsets) else 0
        end_char = offsets[end_idx][1] if end_idx < len(offsets) else len(context)
        
        answer = context[start_char:end_char].strip()
        
        return answer
    
    def evaluate_dataset(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        max_samples: int = None
    ) -> Dict[str, float]:
        """
        Evaluate model on entire dataset.
        
        Args:
            dataset: Validation dataset
            batch_size: Batch size
            max_samples: Maximum samples to evaluate (None for all)
            
        Returns:
            Evaluation metrics
        """
        self.model.eval()
        
        predictions = []
        references = []
        
        # Use subset if specified
        eval_dataset = dataset
        if max_samples:
            eval_dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        logger.info(f"Evaluating on {len(eval_dataset)} samples...")
        
        for example in tqdm(eval_dataset, desc="Evaluating"):
            # Extract prediction
            pred = self.extract_answer(
                example['context'],
                example['question']
            )
            predictions.append(pred)
            
            # Get references
            refs = example['answers']['text'] if 'answers' in example else [example.get('answer', '')]
            references.append(refs)
        
        # Compute metrics
        evaluator = QAEvaluator()
        metrics = evaluator.evaluate_predictions(predictions, references)
        
        logger.info(f"F1 Score: {metrics['F1']:.4f}")
        logger.info(f"EM Score: {metrics['EM']:.4f}")
        
        return {
            'metrics': metrics,
            'predictions': predictions,
            'references': references
        }
    
    def generate_plots(
        self,
        results: Dict,
        output_dir: str = "./plots"
    ):
        """
        Generate evaluation plots.
        
        Args:
            results: Evaluation results
            output_dir: Directory to save plots
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        f1_scores = results['metrics']['scores']['f1_scores']
        em_scores = results['metrics']['scores']['em_scores']
        
        # Plot 1: F1 and EM distribution
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(f1_scores, bins=30, edgecolor='black', alpha=0.7, color='blue')
        axes[0].set_title('F1 Score Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('F1 Score')
        axes[0].set_ylabel('Frequency')
        axes[0].axvline(np.mean(f1_scores), color='red', linestyle='--', label=f"Mean: {np.mean(f1_scores):.4f}")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].hist(em_scores, bins=30, edgecolor='black', alpha=0.7, color='green')
        axes[1].set_title('EM Score Distribution', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('EM Score')
        axes[1].set_ylabel('Frequency')
        axes[1].axvline(np.mean(em_scores), color='red', linestyle='--', label=f"Mean: {np.mean(em_scores):.4f}")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/score_distribution.png', dpi=300, bbox_inches='tight')
        logger.info(f"Score distribution plot saved to {output_dir}/score_distribution.png")
        plt.close()
        
        # Plot 2: Scatter plot of F1 vs EM
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(f1_scores, em_scores, alpha=0.6, s=30, color='purple')
        ax.set_xlabel('F1 Score', fontsize=11)
        ax.set_ylabel('EM Score', fontsize=11)
        ax.set_title('F1 vs EM Scores', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/f1_vs_em.png', dpi=300, bbox_inches='tight')
        logger.info(f"F1 vs EM plot saved to {output_dir}/f1_vs_em.png")
        plt.close()
        
        # Plot 3: Cumulative distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_f1 = np.sort(f1_scores)
        sorted_em = np.sort(em_scores)
        ax.plot(sorted_f1, np.linspace(0, 1, len(sorted_f1)), label='F1 Score', linewidth=2)
        ax.plot(sorted_em, np.linspace(0, 1, len(sorted_em)), label='EM Score', linewidth=2)
        ax.set_xlabel('Score', fontsize=11)
        ax.set_ylabel('Cumulative Probability', fontsize=11)
        ax.set_title('Cumulative Distribution of Scores', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/cumulative_distribution.png', dpi=300, bbox_inches='tight')
        logger.info(f"Cumulative distribution plot saved to {output_dir}/cumulative_distribution.png")
        plt.close()
        
        # Plot 4: Score statistics
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics_data = {
            'F1': [np.mean(f1_scores), np.std(f1_scores), np.min(f1_scores), np.max(f1_scores)],
            'EM': [np.mean(em_scores), np.std(em_scores), np.min(em_scores), np.max(em_scores)]
        }
        
        x = np.arange(2)
        width = 0.2
        
        means = [metrics_data['F1'][0], metrics_data['EM'][0]]
        stds = [metrics_data['F1'][1], metrics_data['EM'][1]]
        
        ax.bar(x, means, width=0.4, yerr=stds, capsize=5, alpha=0.7)
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title('Mean Scores with Standard Deviation', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['F1', 'EM'])
        ax.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/score_statistics.png', dpi=300, bbox_inches='tight')
        logger.info(f"Score statistics plot saved to {output_dir}/score_statistics.png")
        plt.close()
    
    def save_results(self, results: Dict, output_path: str = "eval_results.json"):
        """Save evaluation results to JSON."""
        # Convert to JSON-serializable format
        json_results = {
            'metrics': {
                'F1': float(results['metrics']['F1']),
                'EM': float(results['metrics']['EM']),
                'f1_scores_mean': float(np.mean(results['metrics']['scores']['f1_scores'])),
                'f1_scores_std': float(np.std(results['metrics']['scores']['f1_scores'])),
                'em_scores_mean': float(np.mean(results['metrics']['scores']['em_scores'])),
                'em_scores_std': float(np.std(results['metrics']['scores']['em_scores']))
            },
            'sample_size': len(results['predictions']),
            'timestamp': str(Path.ctime(Path(__file__)))
        }
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


def main():
    """Example evaluation script."""
    # Example usage
    model_path = "bert-base-uncased"
    
    evaluator = QAEvaluationPipeline(model_path)
    
    # Manual evaluation
    context = "John lives in New York. He works as a software engineer."
    question = "Where does John live?"
    
    answer = evaluator.extract_answer(context, question)
    print(f"Question: {question}")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
