"""
Fine-tune BERT model for Question Answering on SQuAD-like data.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, AdamW, get_linear_schedule_with_warmup
from datasets import Dataset
import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QATrainer:
    """Trainer for Question Answering models."""
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str = None,
        output_dir: str = "./outputs"
    ):
        """
        Initialize trainer.
        
        Args:
            model_name: Pre-trained model identifier
            device: Device to use (cuda or cpu)
            output_dir: Directory to save outputs
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.to(self.device)
        
        self.training_logs = []
        
    def prepare_dataloader(
        self,
        dataset: Dataset,
        batch_size: int = 16,
        shuffle: bool = True
    ) -> DataLoader:
        """
        Create DataLoader from dataset.
        
        Args:
            dataset: HF dataset
            batch_size: Batch size
            shuffle: Whether to shuffle
            
        Returns:
            DataLoader instance
        """
        def collate_fn(batch):
            return {
                'input_ids': torch.tensor([item['input_ids'] for item in batch]).to(self.device),
                'attention_mask': torch.tensor([item['attention_mask'] for item in batch]).to(self.device),
                'token_type_ids': torch.tensor([item['token_type_ids'] for item in batch]).to(self.device),
                'start_positions': torch.tensor([item['start_positions'] for item in batch]).to(self.device),
                'end_positions': torch.tensor([item['end_positions'] for item in batch]).to(self.device),
            }
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn
        )
    
    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset = None,
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 0,
        logging_steps: int = 100,
        save_steps: int = 500
    ) -> Dict:
        """
        Fine-tune model on training data.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
            logging_steps: Steps between logging
            save_steps: Steps between model saves
            
        Returns:
            Training results dictionary
        """
        logger.info("Starting training...")
        logger.info(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}")
        
        train_dataloader = self.prepare_dataloader(train_dataset, batch_size, shuffle=True)
        
        total_steps = len(train_dataloader) * epochs
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        best_loss = float('inf')
        step = 0
        
        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch + 1}/{epochs}")
            
            self.model.train()
            total_loss = 0
            progress_bar = tqdm(train_dataloader, desc="Training")
            
            for batch_idx, batch in enumerate(progress_bar):
                optimizer.zero_grad()
                
                outputs = self.model(**batch)
                loss = outputs.loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                step += 1
                
                progress_bar.set_postfix({'loss': loss.item()})
                
                if step % logging_steps == 0:
                    avg_loss = total_loss / (batch_idx + 1)
                    logger.info(f"Step {step}, Loss: {avg_loss:.4f}")
                    
                    log_entry = {
                        'step': step,
                        'epoch': epoch + 1,
                        'loss': avg_loss,
                        'timestamp': datetime.now().isoformat()
                    }
                    self.training_logs.append(log_entry)
                
                if step % save_steps == 0:
                    save_path = self.output_dir / f"checkpoint-{step}"
                    self.save_model(save_path)
                    logger.info(f"Model saved to {save_path}")
            
            epoch_loss = total_loss / len(train_dataloader)
            logger.info(f"Epoch {epoch + 1} Average Loss: {epoch_loss:.4f}")
            
            # Validation
            if val_dataset:
                val_loss = self.evaluate(val_dataset, batch_size)
                logger.info(f"Validation Loss: {val_loss:.4f}")
                
                if val_loss < best_loss:
                    best_loss = val_loss
                    self.save_model(self.output_dir / "best_model")
                    logger.info("Best model saved!")
        
        logger.info("Training complete!")
        self.save_training_logs()
        
        return {
            'epochs': epochs,
            'final_loss': epoch_loss,
            'best_loss': best_loss,
            'total_steps': step
        }
    
    def evaluate(self, val_dataset: Dataset, batch_size: int = 32) -> float:
        """
        Evaluate model on validation set.
        
        Args:
            val_dataset: Validation dataset
            batch_size: Batch size
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        val_dataloader = self.prepare_dataloader(val_dataset, batch_size, shuffle=False)
        
        total_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validating"):
                outputs = self.model(**batch)
                loss = outputs.loss
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_dataloader)
        return avg_loss
    
    def save_model(self, save_path: str):
        """Save model and tokenizer."""
        Path(save_path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, model_path: str):
        """Load model from checkpoint."""
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        logger.info(f"Model loaded from {model_path}")
    
    def save_training_logs(self):
        """Save training logs to JSON."""
        log_path = self.output_dir / "training_logs.json"
        with open(log_path, 'w') as f:
            json.dump(self.training_logs, f, indent=2)
        logger.info(f"Training logs saved to {log_path}")


def main():
    """Example training script."""
    from data_loader import SQuADDataLoader, create_train_val_split
    
    # Load data
    data_loader = SQuADDataLoader(max_length=384)
    
    # Load from Hugging Face (using demo dataset for example)
    dataset = data_loader.load_squad_data("squad", split="train[:5%]")  # Use 5% for demo
    
    # Preprocess
    processed_dataset = data_loader.prepare_dataset(dataset, training=True)
    
    # Split
    train_dataset, val_dataset = create_train_val_split(processed_dataset, train_size=0.8)
    
    # Train
    trainer = QATrainer(output_dir="./qa_outputs")
    
    results = trainer.train(
        train_dataset,
        val_dataset,
        epochs=2,
        batch_size=8,
        learning_rate=2e-5,
        warmup_steps=100,
        logging_steps=50,
        save_steps=200
    )
    
    print("Training Results:", results)
    
    # Save final model
    trainer.save_model("./qa_outputs/final_model")


if __name__ == "__main__":
    main()
