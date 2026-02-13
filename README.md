# Context-Aware Question Answering System

A production-ready question answering system that uses BERT for extractive question answering on SQuAD-like data.

## Features

- **BERT Fine-tuning**: Pre-trained BERT model fine-tuned for QA tasks
- **SQuAD Support**: Load and preprocess SQuAD-formatted JSON data
- **Multiple Interfaces**: CLI, Flask API, and programmatic Python interface
- **Comprehensive Evaluation**: F1 and Exact Match (EM) scores with visualizations
- **Batch Processing**: Support for batch question answering
- **GPU Support**: Automatic CUDA support when available

## Project Structure

```
.
├── data_loader.py          # Data loading and preprocessing
├── train.py                # Model training
├── evaluate.py             # Evaluation and metrics
├── metrics.py              # F1 and EM scoring
├── cli.py                  # Command-line interface
├── api.py                  # Flask REST API
├── examples.py             # Complete examples
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Installation

1. Clone or download the project

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Quick Start

### Option 1: Interactive CLI

```bash
python cli.py --interactive --model_path bert-base-uncased
```

### Option 2: Command-line QA

```bash
python cli.py \
  --model_path bert-base-uncased \
  --context "Albert Einstein was born in Germany" \
  --question "Where was Einstein born?"
```

### Option 3: Flask API

Start the API server:
```bash
python api.py --port 5000
```

Test the API:
```bash
curl -X POST http://localhost:5000/answer \
  -H 'Content-Type: application/json' \
  -d '{
    "context": "Paris is the capital of France",
    "question": "What is the capital of France?"
  }'
```

## Detailed Usage

### Training a New Model

```python
from data_loader import SQuADDataLoader, create_train_val_split
from train import QATrainer

# Load data
data_loader = SQuADDataLoader(max_length=384)
dataset = data_loader.load_squad_data("squad", split="train[:10%]")

# Preprocess
processed = data_loader.prepare_dataset(dataset, training=True)
train_set, val_set = create_train_val_split(processed, train_size=0.8)

# Train
trainer = QATrainer(output_dir="./outputs")
results = trainer.train(
    train_set,
    val_set,
    epochs=3,
    batch_size=16,
    learning_rate=2e-5,
    warmup_steps=500
)

# Save model
trainer.save_model("./outputs/final_model")
```

### Evaluating Model Performance

```python
from evaluate import QAEvaluationPipeline

# Initialize evaluator
evaluator = QAEvaluationPipeline("./outputs/final_model")

# Evaluate on dataset
results = evaluator.evaluate_dataset(val_dataset, batch_size=32)

# Generate plots
evaluator.generate_plots(results, output_dir="./plots")

# Save results
evaluator.save_results(results, "./outputs/eval_results.json")
```

### Using the Model Programmatically

```python
from cli import QACLIInterface

# Initialize
qa_cli = QACLIInterface("./outputs/final_model")

# Single question
result = qa_cli.answer_question(
    context="The Great Wall of China is very long",
    question="How long is the Great Wall?"
)

# Batch evaluation
qa_pairs = [
    {'context': '...', 'question': '...', 'reference': '...'},
    {'context': '...', 'question': '...', 'reference': '...'}
]
batch_results = qa_cli.batch_evaluate(qa_pairs)
```

## API Endpoints

### GET `/health`
Health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "device": "cuda",
    "model_loaded": true
}
```

### POST `/answer`
Answer a single question.

**Request:**
```json
{
    "context": "Context paragraph",
    "question": "Your question?",
    "max_answer_length": 30
}
```

**Response:**
```json
{
    "question": "Your question?",
    "answer": "Answer text",
    "confidence": 0.95,
    "start_position": 5,
    "end_position": 10
}
```

### POST `/batch_answer`
Answer multiple questions.

**Request:**
```json
{
    "qa_pairs": [
        {"context": "...", "question": "..."},
        {"context": "...", "question": "..."}
    ]
}
```

### GET `/models`
Get model information.

## Command-line Options

### train.py
```bash
python train.py \
  --model_name bert-base-uncased \
  --epochs 3 \
  --batch_size 16 \
  --learning_rate 2e-5 \
  --output_dir ./outputs
```

### cli.py
```bash
# Interactive mode
python cli.py --interactive

# Single question
python cli.py --context "..." --question "..."

# Custom model
python cli.py --model_path ./custom_model --interactive
```

### api.py
```bash
# Start API
python api.py --port 5000 --debug

# Specify model
python api.py --model_path ./custom_model --host 0.0.0.0
```

### evaluate.py
```bash
# Evaluate and generate plots
python evaluate.py \
  --model_path ./model \
  --dataset_path ./data.json \
  --output_dir ./plots
```

## Evaluation Metrics

### F1 Score
Token-level overlap between predicted and reference answers.
- Range: 0-1
- Higher is better
- Normalized: removes articles, punctuation, lowercases

### Exact Match (EM)
Binary score indicating exact match after normalization.
- Range: 0-1 (percentage of exact matches)
- Higher is better

## Performance Optimization

### GPU Usage
The system automatically uses CUDA if available:
```python
trainer = QATrainer(device="cuda")  # Explicit GPU
trainer = QATrainer(device="cpu")   # CPU only
```

### Batch Size
Adjust batch size based on GPU memory:
- GPU with 8GB: batch_size=16
- GPU with 16GB: batch_size=32
- CPU: batch_size=8

### Model Size
Use smaller models for faster inference:
```python
# Faster inference
trainer = QATrainer(model_name="distilbert-base-uncased")

# Better performance (slower)
trainer = QATrainer(model_name="bert-large-uncased")
```

## Data Format

### Expected SQuAD JSON Format
```json
{
    "data": [
        {
            "title": "Article Title",
            "paragraphs": [
                {
                    "context": "Context paragraph text",
                    "qas": [
                        {
                            "id": "q1",
                            "question": "Question text?",
                            "answers": [
                                {
                                    "text": "Answer text",
                                    "answer_start": 0
                                }
                            ],
                            "is_impossible": false
                        }
                    ]
                }
            ]
        }
    ]
}
```

### Loading Custom Data
```python
from data_loader import SQuADDataLoader

loader = SQuADDataLoader()
dataset = loader.load_custom_squad_json("path/to/data.json")
```

## Troubleshooting

### Out of Memory (OOM)
- Reduce batch size
- Use gradient accumulation
- Try a smaller model variant

### Slow Training
- Reduce dataset size for testing
- Use mixed precision training
- Enable GPU acceleration

### Model Not Loading
- Ensure model path is correct
- Check file permissions
- Verify model format (should have config.json, pytorch_model.bin)

## Examples

Run the complete example suite:
```bash
python examples.py
```

This includes:
1. Data loading
2. Preprocessing
3. Training
4. Inference
5. Evaluation
6. API usage
7. CLI usage

## Related Projects

- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)
- [PyTorch](https://pytorch.org/)

## License

MIT License - Feel free to use this project for personal or commercial purposes.

## Citation

If you use this in research, please cite:

```bibtex
@software{qa_system_2024,
  title = {Context-Aware Question Answering System},
  year = {2024},
  author = {Your Name},
  note = {BERT-based extractive QA system}
}
```

## Support

For issues or questions:
1. Check the examples
2. Review the docstrings in source code
3. Test with the provided examples first
4. Check GPU/CUDA availability with `torch.cuda.is_available()`

## Future Enhancements

- [ ] Multi-GPU support
- [ ] Generative QA (abstractive)
- [ ] Document retrieval integration
- [ ] Multi-language support
- [ ] Model quantization
- [ ] ONNX export
- [ ] Web UI dashboard
- [ ] Batch inference optimization
