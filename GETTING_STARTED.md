# Getting Started Guide

## System Requirements

- **Python**: 3.8+
- **RAM**: 8GB minimum (16GB+ recommended for training)
- **GPU** (Optional): NVIDIA GPU with CUDA support for faster training
- **Storage**: 1-2GB for models and data

## Step 1: Installation

### Clone the Repository
```bash
cd "C:\Users\Admin\Desktop\New folder (2)"
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Verify Installation
```bash
python test_utils.py
```

You should see output confirming all imports are successful and GPU availability.

## Step 2: Quick Demo

### Option A: Run CLI Demo
```bash
python cli.py \
  --context "Paris is the capital of France" \
  --question "What is the capital of France?"
```

### Option B: Interactive Mode
```bash
python cli.py --interactive
```

### Option C: Run Examples
```bash
python examples.py
```

## Step 3: More Advanced Usage

### Training a Custom Model

1. **Prepare your data** in SQuAD format (see `sample_data.json`)

2. **Load and preprocess**:
```python
from data_loader import SQuADDataLoader, create_train_val_split

# Load data
loader = SQuADDataLoader(max_length=384)
dataset = loader.load_squad_data("squad", split="train[:1%]")

# Preprocess
processed = loader.prepare_dataset(dataset)

# Split
train_set, val_set = create_train_val_split(processed, train_size=0.8)
```

3. **Train**:
```python
from train import QATrainer

trainer = QATrainer(output_dir="./my_models")
results = trainer.train(
    train_set,
    val_set,
    epochs=2,
    batch_size=16
)

trainer.save_model("./my_models/final")
```

### Using Flask API

**Terminal 1: Start server**
```bash
python api.py --port 5000
```

**Terminal 2: Test API**
```python
import requests

response = requests.post(
    'http://localhost:5000/answer',
    json={
        'context': 'Paris is the capital of France',
        'question': 'What is the capital of France?'
    }
)

print(response.json())
```

### Evaluation and Visualization

```python
from evaluate import QAEvaluationPipeline

# Initialize
evaluator = QAEvaluationPipeline("./my_models/final")

# Evaluate on validation data
results = evaluator.evaluate_dataset(val_dataset, batch_size=32)

# Generate plots
evaluator.generate_plots(results, output_dir="./plots")

# Save results
evaluator.save_results(results, "./eval_results.json")
```

## Step 4: Using Pre-trained Models

The system supports any HuggingFace model compatible with `AutoModelForQuestionAnswering`:

### BERT Models
```python
# Standard BERT
trainer = QATrainer(model_name="bert-base-uncased")

# Larger BERT
trainer = QATrainer(model_name="bert-large-uncased")

# RoBERTa
trainer = QATrainer(model_name="roberta-base")

# DistilBERT (faster, smaller)
trainer = QATrainer(model_name="distilbert-base-uncased")
```

## Common Tasks

### Answer a Single Question
```python
from cli import QACLIInterface

qa = QACLIInterface("bert-base-uncased")
result = qa.answer_question(
    context="Albert Einstein was born in Germany",
    question="Where was Einstein born?"
)
print(result['top_answer'])
```

### Batch Processing
```python
qa_pairs = [
    {
        'context': 'Paris is the capital of France',
        'question': 'What is the capital of France?'
    },
    {
        'context': 'London is the capital of England',
        'question': 'What is England\'s capital?'
    }
]

results = qa.batch_evaluate(qa_pairs)
print(f"Accuracy: {results['accuracy']:.2%}")
```

### Load Custom SQuAD JSON
```python
from data_loader import SQuADDataLoader

loader = SQuADDataLoader()
dataset = loader.load_custom_squad_json("path/to/data.json")
```

## Troubleshooting

### 1. **Out of Memory Error**
```python
# Reduce batch size
trainer = QATrainer()
trainer.train(train_set, val_set, batch_size=8)

# Or use a smaller model
trainer = QATrainer(model_name="distilbert-base-uncased")
```

### 2. **Slow Training**
```python
# Use a smaller dataset for testing
dataset = loader.load_squad_data("squad", split="train[:5%]")

# Use fewer epochs
trainer.train(train_set, val_set, epochs=1)
```

### 3. **CUDA Out of Memory**
```bash
# Clear cache
import torch
torch.cuda.empty_cache()

# Or use CPU
trainer = QATrainer(device="cpu")
```

### 4. **Module Not Found**
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

## Performance Tips

### For Faster Inference
1. Use GPU with CUDA
2. Use smaller models
3. Use batch processing

### For Better Accuracy
1. Increase training data
2. Increase training epochs
3. Use larger models (bert-large-uncased)
4. Fine-tune with domain-specific data

### For Production
1. Use quantized models
2. Export to ONNX
3. Use batch inference
4. Cache model in memory

## Monitoring Training

Training logs are automatically saved to `./outputs/training_logs.json`.

To visualize:
```python
import json
import matplotlib.pyplot as plt

with open('./outputs/training_logs.json') as f:
    logs = json.load(f)

steps = [log['step'] for log in logs]
losses = [log['loss'] for log in logs]

plt.plot(steps, losses)
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.savefig('training_loss.png')
```

## API Reference Summary

### CLI Commands
```bash
# Interactive mode
python cli.py --interactive

# Single Q&A
python cli.py --context "..." --question "..."

# Custom model
python cli.py --model_path /path/to/model
```

### Flask API
```bash
# Start server
python api.py --port 5000

# Health check
curl http://localhost:5000/health

# Answer question
curl -X POST http://localhost:5000/answer \
  -H 'Content-Type: application/json' \
  -d '{"context":"...","question":"..."}'
```

### Python API
```python
# Training
from train import QATrainer
trainer = QATrainer()
trainer.train(train_set, val_set, epochs=3)

# Inference
from cli import QACLIInterface
qa = QACLIInterface("model_path")
result = qa.answer_question(context, question)

# Evaluation
from evaluate import QAEvaluationPipeline
evaluator = QAEvaluationPipeline("model_path")
metrics = evaluator.evaluate_dataset(dataset)
```

## Next Steps

1. **Explore Examples**: Run `python examples.py`
2. **Read Documentation**: Check README.md
3. **Try Training**: Use your own SQuAD data
4. **Deploy**: Use Flask API for production
5. **Optimize**: Fine-tune hyperparameters
6. **Extend**: Add custom preprocessing or models

## Support & Resources

- **Hugging Face**: https://huggingface.co/
- **PyTorch**: https://pytorch.org/
- **SQuAD**: https://rajpurkar.github.io/SQuAD-explorer/
- **BERT Paper**: https://arxiv.org/abs/1810.04805

## Quick Commands Reference

| Task | Command |
|------|---------|
| Install | `pip install -r requirements.txt` |
| Test | `python test_utils.py` |
| Demo | `python cli.py --context "..." --question "..."` |
| Interactive | `python cli.py --interactive` |
| API | `python api.py` |
| Examples | `python examples.py` |
| Training | `python train.py` |
| Evaluate | `python evaluate.py` |

## License

MIT License - See LICENSE file for details
