"""
Complete end-to-end example demonstrating the QA system.
"""

import json
import torch
import logging
from pathlib import Path
from data_loader import SQuADDataLoader, create_train_val_split
from train import QATrainer
from evaluate import QAEvaluationPipeline
from cli import QACLIInterface

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def example_1_data_loading():
    """Example 1: Load and preprocess SQuAD data."""
    logger.info("\n" + "="*70)
    logger.info("Example 1: Data Loading and Preprocessing")
    logger.info("="*70)
    
    # Initialize data loader
    data_loader = SQuADDataLoader(model_name="bert-base-uncased", max_length=384)
    
    # Load SQuAD dataset (using small sample for demo)
    dataset = data_loader.load_squad_data("squad", split="train[:1%]")
    logger.info(f"Loaded {len(dataset)} samples")
    
    # Show sample
    sample = dataset[0]
    logger.info(f"\nSample Question: {sample['question']}")
    logger.info(f"Sample Context: {sample['context'][:200]}...")
    logger.info(f"Sample Answer: {sample['answers']['text'][0]}")
    
    return dataset, data_loader


def example_2_preprocessing(dataset, data_loader):
    """Example 2: Preprocess dataset for training."""
    logger.info("\n" + "="*70)
    logger.info("Example 2: Dataset Preprocessing")
    logger.info("="*70)
    
    # Preprocess dataset
    processed_dataset = data_loader.prepare_dataset(dataset, training=True)
    
    logger.info(f"Processed dataset size: {len(processed_dataset)}")
    logger.info(f"Sample keys: {processed_dataset.column_names}")
    
    # Split into train/val
    train_dataset, val_dataset = create_train_val_split(processed_dataset, train_size=0.8)
    
    logger.info(f"Train set size: {len(train_dataset)}")
    logger.info(f"Validation set size: {len(val_dataset)}")
    
    return train_dataset, val_dataset


def example_3_training(train_dataset, val_dataset):
    """Example 3: Fine-tune BERT model."""
    logger.info("\n" + "="*70)
    logger.info("Example 3: Model Fine-tuning")
    logger.info("="*70)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Initialize trainer
    trainer = QATrainer(
        model_name="bert-base-uncased",
        device=device,
        output_dir="./qa_model_outputs"
    )
    
    # Train model (using minimal parameters for demo)
    results = trainer.train(
        train_dataset,
        val_dataset,
        epochs=1,  # 1 epoch for quick demo
        batch_size=8,
        learning_rate=2e-5,
        warmup_steps=50,
        logging_steps=20,
        save_steps=100
    )
    
    logger.info(f"Training Results: {results}")
    
    # Save model
    model_path = "./qa_model_outputs/final_model"
    trainer.save_model(model_path)
    logger.info(f"Model saved to {model_path}")
    
    return model_path


def example_4_inference():
    """Example 4: Use trained model for inference."""
    logger.info("\n" + "="*70)
    logger.info("Example 4: Model Inference")
    logger.info("="*70)
    
    model_path = "./qa_model_outputs/final_model"
    
    if not Path(model_path).exists():
        logger.warning(f"Model not found at {model_path}. Using default bert-base-uncased")
        model_path = "bert-base-uncased"
    
    # Initialize CLI interface
    qa_cli = QACLIInterface(model_path)
    
    # Example context and questions
    examples = [
        {
            'context': 'Albert Einstein was born in Germany in 1879. He developed the theory of relativity.',
            'question': 'When was Einstein born?'
        },
        {
            'context': 'The Great Wall of China is one of the most impressive structures in history. It was built over many centuries.',
            'question': 'What is the Great Wall of China?'
        },
        {
            'context': 'Machine learning is a subset of artificial intelligence that enables systems to learn from data.',
            'question': 'What is machine learning?'
        }
    ]
    
    logger.info("\nExample Predictions:")
    for i, example in enumerate(examples, 1):
        logger.info(f"\nExample {i}:")
        logger.info(f"Context: {example['context']}")
        logger.info(f"Question: {example['question']}")
        
        result = qa_cli.answer_question(example['context'], example['question'])
        logger.info(f"Answer: {result['top_answer']}")
        logger.info(f"Confidence: {result['answers'][0]['confidence']:.4f}")


def example_5_evaluation():
    """Example 5: Evaluate model on validation set."""
    logger.info("\n" + "="*70)
    logger.info("Example 5: Model Evaluation")
    logger.info("="*70)
    
    model_path = "./qa_model_outputs/final_model"
    
    if not Path(model_path).exists():
        logger.warning(f"Model not found at {model_path}. Using default bert-base-uncased")
        model_path = "bert-base-uncased"
    
    # Initialize evaluator
    evaluator = QAEvaluationPipeline(model_path)
    
    # Manual evaluation
    test_cases = [
        {
            'context': 'Paris is the capital of France.',
            'question': 'What is the capital of France?',
            'reference': ['Paris']
        },
        {
            'context': 'The Eiffel Tower is located in Paris, France.',
            'question': 'Where is the Eiffel Tower?',
            'reference': ['Paris', 'Paris, France']
        }
    ]
    
    predictions = []
    references = []
    
    for case in test_cases:
        pred = evaluator.extract_answer(case['context'], case['question'])
        predictions.append(pred)
        references.append(case['reference'])
        
        logger.info(f"Q: {case['question']}")
        logger.info(f"Answer: {pred}")
        logger.info(f"Reference: {case['reference']}\n")
    
    # Save evaluation results
    results_path = "./qa_model_outputs/evaluation_results.json"
    eval_results = {
        'num_examples': len(test_cases),
        'examples': [
            {
                'question': case['question'],
                'answer': pred,
                'reference': ref
            }
            for case, pred, ref in zip(test_cases, predictions, references)
        ]
    }
    
    Path("./qa_model_outputs").mkdir(exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    logger.info(f"Evaluation results saved to {results_path}")


def example_6_api_usage():
    """Example 6: Using Flask API."""
    logger.info("\n" + "="*70)
    logger.info("Example 6: Flask API Usage")
    logger.info("="*70)
    
    logger.info("\nTo use the Flask API:")
    logger.info("1. Start the API server:")
    logger.info("   python api.py --model_path ./qa_model_outputs/final_model --port 5000")
    logger.info("\n2. Make requests to the API:")
    logger.info("   curl -X POST http://localhost:5000/answer \\")
    logger.info("     -H 'Content-Type: application/json' \\")
    logger.info("     -d '{\"context\": \"...\", \"question\": \"...\"}'")
    logger.info("\n3. Check API health:")
    logger.info("   curl http://localhost:5000/health")


def example_7_cli_usage():
    """Example 7: Using CLI interface."""
    logger.info("\n" + "="*70)
    logger.info("Example 7: CLI Interface Usage")
    logger.info("="*70)
    
    logger.info("\nTo use the CLI interface:")
    logger.info("\n1. Single question mode:")
    logger.info("   python cli.py --model_path ./qa_model_outputs/final_model \\")
    logger.info("     --context 'Your context here' --question 'Your question here'")
    logger.info("\n2. Interactive mode:")
    logger.info("   python cli.py --model_path ./qa_model_outputs/final_model --interactive")


def main():
    """Run all examples."""
    logger.info("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║     Context-Aware Question Answering System - Examples             ║
    ║                   Powered by BERT and PyTorch                      ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    try:
        # Example 1: Data Loading
        dataset, data_loader = example_1_data_loading()
        
        # Example 2: Preprocessing
        train_dataset, val_dataset = example_2_preprocessing(dataset, data_loader)
        
        # Example 3: Training (optional - comment out for faster execution)
        # model_path = example_3_training(train_dataset, val_dataset)
        
        # Example 4: Inference
        example_4_inference()
        
        # Example 5: Evaluation
        example_5_evaluation()
        
        # Example 6: API usage information
        example_6_api_usage()
        
        # Example 7: CLI usage information
        example_7_cli_usage()
        
        logger.info("\n" + "="*70)
        logger.info("All examples completed successfully!")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"Error running examples: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
