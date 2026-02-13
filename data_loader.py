"""
Data loading and preprocessing for SQuAD-like datasets.
"""

import json
import numpy as np
from typing import Dict, List, Tuple
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SQuADDataLoader:
    """Load and preprocess SQuAD-formatted data."""
    
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 384):
        """
        Initialize data loader.
        
        Args:
            model_name: Pre-trained model identifier
            max_length: Maximum sequence length
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        
    def load_squad_data(self, dataset_name: str = "squad", split: str = None) -> Dict:
        """
        Load SQuAD dataset from Hugging Face.
        
        Args:
            dataset_name: Dataset identifier (e.g., "squad", "squad_v2")
            split: Specific split to load ("train", "validation", or None for both)
            
        Returns:
            Dataset or dictionary of datasets
        """
        logger.info(f"Loading {dataset_name} dataset...")
        
        if split:
            dataset = load_dataset(dataset_name, split=split)
        else:
            dataset = load_dataset(dataset_name)
            
        logger.info(f"Dataset loaded successfully. Splits: {dataset.keys() if hasattr(dataset, 'keys') else split}")
        return dataset
    
    def load_custom_squad_json(self, json_path: str) -> Dict:
        """
        Load custom SQuAD-formatted JSON file.
        
        Args:
            json_path: Path to custom JSON file
            
        Returns:
            Loaded dataset
        """
        logger.info(f"Loading custom SQuAD JSON from {json_path}...")
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Convert to HF Dataset format
        examples = []
        for article in data['data']:
            for paragraph in article['paragraphs']:
                context = paragraph['context']
                for qa in paragraph['qas']:
                    question = qa['question']
                    qa_id = qa['id']
                    
                    if qa['answers']:
                        answer_text = qa['answers'][0]['text']
                        answer_start = qa['answers'][0]['answer_start']
                    else:
                        answer_text = ""
                        answer_start = -1
                    
                    examples.append({
                        'id': qa_id,
                        'context': context,
                        'question': question,
                        'answers': {
                            'text': [a['text'] for a in qa['answers']],
                            'answer_start': [a['answer_start'] for a in qa['answers']]
                        }
                    })
        
        dataset = Dataset.from_dict({
            'id': [e['id'] for e in examples],
            'context': [e['context'] for e in examples],
            'question': [e['question'] for e in examples],
            'answers': [e['answers'] for e in examples]
        })
        
        logger.info(f"Loaded {len(dataset)} examples from custom JSON")
        return dataset
    
    def prepare_dataset(self, dataset: Dataset, training: bool = True) -> Dataset:
        """
        Tokenize and prepare dataset for model.
        
        Args:
            dataset: Raw dataset
            training: Whether this is training data
            
        Returns:
            Preprocessed dataset
        """
        logger.info(f"Preprocessing {'training' if training else 'validation'} dataset...")
        
        def preprocess_function(examples):
            questions = [q.strip() for q in examples["question"]]
            contexts = [c.strip() for c in examples["context"]]
            
            # Tokenize questions and contexts
            tokenized_examples = self.tokenizer(
                questions,
                contexts,
                truncation="only_second",
                max_length=self.max_length,
                stride=128,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding="max_length",
            )
            
            sample_map = tokenized_examples.pop("overflow_to_sample_mapping")
            offset_mapping = tokenized_examples.pop("offset_mapping")
            
            tokenized_examples["start_positions"] = []
            tokenized_examples["end_positions"] = []
            
            for i, offsets in enumerate(offset_mapping):
                input_ids = tokenized_examples["input_ids"][i]
                cls_index = input_ids.index(self.tokenizer.cls_token_id)
                
                sample_index = sample_map[i]
                answers = examples["answers"][sample_index]
                
                if len(answers["answer_start"]) == 0:
                    tokenized_examples["start_positions"].append(cls_index)
                    tokenized_examples["end_positions"].append(cls_index)
                else:
                    start_char = answers["answer_start"][0]
                    end_char = start_char + len(answers["text"][0])
                    
                    token_start_index = 0
                    for idx, offset in enumerate(offsets):
                        if offset[0] >= start_char:
                            token_start_index = idx
                            break
                    
                    token_end_index = 0
                    for idx in range(len(offsets) - 1, -1, -1):
                        if offset[1] <= end_char:
                            token_end_index = idx
                            break
                    
                    if token_start_index <= token_end_index:
                        tokenized_examples["start_positions"].append(token_start_index)
                        tokenized_examples["end_positions"].append(token_end_index + 1)
                    else:
                        tokenized_examples["start_positions"].append(cls_index)
                        tokenized_examples["end_positions"].append(cls_index)
            
            return tokenized_examples
        
        processed = dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Processing dataset"
        )
        
        logger.info(f"Preprocessing complete. Dataset size: {len(processed)}")
        return processed


def create_train_val_split(dataset: Dataset, train_size: float = 0.8, seed: int = 42) -> Tuple[Dataset, Dataset]:
    """
    Split dataset into train and validation sets.
    
    Args:
        dataset: Full dataset
        train_size: Proportion for training
        seed: Random seed
        
    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    split = dataset.train_test_split(test_size=1-train_size, seed=seed)
    return split['train'], split['test']
