# 📑 Project Index & Quick Reference

## 📁 File Structure & Descriptions

### 🎯 START HERE
- **`main.py`** ⭐
  - Interactive menu-driven interface
  - Best entry point for beginners
  - Run with: `python main.py`

- **`GETTING_STARTED.md`** ⭐
  - Step-by-step setup guide
  - Common tasks and examples
  - Troubleshooting tips

- **`WINDOWS_SETUP.md`** ⭐ (Windows users)
  - Windows-specific setup instructions
  - GPU configuration guide
  - Common Windows issues & solutions

---

## 🔧 Core Modules

### Data & Training
| File | Purpose | Key Classes |
|------|---------|-------------|
| `data_loader.py` | Load and preprocess SQuAD data | `SQuADDataLoader` |
| `train.py` | Fine-tune BERT models | `QATrainer` |
| `metrics.py` | Calculate evaluation metrics | `QAEvaluator`, F1/EM functions |
| `config.py` | Configuration settings | Global constants |

### Examples import structure:
```python
from data_loader import SQuADDataLoader, create_train_val_split
from train import QATrainer
from evaluate import QAEvaluationPipeline
from metrics import f1_score, exact_match_score
```

---

## 🖥️ User Interfaces

### Command-Line Interface
| File | Command | Purpose |
|------|---------|---------|
| `cli.py` | `python cli.py --interactive` | Interactive Q&A mode |
| `cli.py` | `python cli.py --context "..." --question "..."` | Single question |
| `cli.py` | `python cli.py --model_path <path>` | Use custom model |

**Key Class**: `QACLIInterface`

### REST API (Flask)
| File | Command | Purpose |
|------|---------|---------|
| `api.py` | `python api.py --port 5000` | Start API server |
| `api.py` | `curl http://localhost:5000/health` | Health check |
| `api.py` | `POST /answer` | Answer single question |
| `api.py` | `POST /batch_answer` | Batch processing |

**Key Class**: `QAFlaskAPI`

### Menu System
| File | Command | Purpose |
|------|---------|---------|
| `main.py` | `python main.py` | Interactive menu |
| `quickstart.py` | `python quickstart.py install` | Quick commands |

---

## 📚 Documentation Files

| File | Content |
|------|---------|
| **README.md** | Complete project documentation, API reference |
| **GETTING_STARTED.md** | Step-by-step setup & usage guide |
| **WINDOWS_SETUP.md** | Windows-specific setup (PowerShell/CMD) |
| **PROJECT_SUMMARY.md** | Project overview & deliverables |
| **INDEX.md** | This file - quick navigation |

---

## 🧪 Testing & Examples

| File | Purpose | Run with |
|------|---------|----------|
| `test_utils.py` | Unit tests & validation | `python test_utils.py` |
| `examples.py` | Complete end-to-end demos | `python examples.py` |
| `sample_data.json` | Example SQuAD data | Reference for custom data |

---

## ⚙️ Configuration

- **`config.py`** - All configurable parameters
- **`requirements.txt`** - Python dependencies
- **`.gitignore`** - Git exclusions

---

## 🚀 Quick Start Paths

### Path 1: Just Try It (5 minutes)
```bash
1. pip install -r requirements.txt
2. python main.py
3. Select option "3 - Answer a Question"
```

### Path 2: Run Examples (10 minutes)
```bash
1. pip install -r requirements.txt
2. python examples.py
```

### Path 3: Interactive Mode (15 minutes)
```bash
1. pip install -r requirements.txt
2. python cli.py --interactive
3. Enter context and ask questions
```

### Path 4: Start API Server (20 minutes)
```bash
1. pip install -r requirements.txt
2. python api.py
3. Open new terminal
4. Test with curl or Python requests
```

### Path 5: Full Training (1+ hours)
```bash
1. pip install -r requirements.txt
2. python train.py
3. Check outputs/ directory for trained model
4. python evaluate.py
```

---

## 📖 Common Tasks & How-To's

### Task: Answer a Question
```bash
python cli.py --context "..." --question "..."
```
See: `GETTING_STARTED.md` → "Common Tasks" → "Answer a Single Question"

### Task: Train a Custom Model
```bash
# See examples.py or train.py
python train.py
```
See: `GETTING_STARTED.md` → "Step 3: More Advanced Usage"

### Task: Deploy API
```bash
python api.py --port 5000
```
See: `README.md` → "API Endpoints"

### Task: Evaluate Performance
```bash
python evaluate.py
```
See: `GETTING_STARTED.md` → "Evaluation and Visualization"

### Task: Batch Processing
```python
# See examples.py
qa_pairs = [...]
results = qa.batch_evaluate(qa_pairs)
```
See: `README.md` → "Batch Processing"

---

## 🔍 Finding Documentation

### I want to...
| Need | File | Section |
|------|------|---------|
| Set up on Windows | WINDOWS_SETUP.md | Top |
| Get started quickly | GETTING_STARTED.md | "Step 2: Quick Demo" |
| Use the CLI | README.md | "Command-line Options" |
| Use the API | README.md | "API Endpoints" |
| Train a model | GETTING_STARTED.md | "Step 3" |
| Understand code | README.md | "Usage" sections |
| Fix problems | GETTING_STARTED.md | "Troubleshooting" |

---

## 🎓 Function Reference Quick Lookup

### Data Loading
```python
from data_loader import SQuADDataLoader
loader = SQuADDataLoader()
dataset = loader.load_squad_data("squad", split="train")
processed = loader.prepare_dataset(dataset)
```

### Training
```python
from train import QATrainer
trainer = QATrainer(output_dir="./outputs")
trainer.train(train_set, val_set, epochs=3, batch_size=16)
trainer.save_model("./outputs/model")
```

### Inference
```python
from cli import QACLIInterface
qa = QACLIInterface("model_path")
result = qa.answer_question(context, question)
```

### Evaluation
```python
from evaluate import QAEvaluationPipeline
evaluator = QAEvaluationPipeline("model_path")
results = evaluator.evaluate_dataset(dataset)
evaluator.generate_plots(results)
```

### API
```bash
curl -X POST http://localhost:5000/answer \
  -H 'Content-Type: application/json' \
  -d '{"context":"...","question":"..."}'
```

---

## 📊 Output Locations

After running various commands:
- **Training outputs** → `./outputs/` or `./qa_model_outputs/`
- **Training logs** → `./outputs/training_logs.json`
- **Plots** → `./plots/` or specified output directory
- **Evaluation results** → `eval_results.json`
- **Models** → `./outputs/best_model/` or `./outputs/final_model/`

---

## 🔧 Troubleshooting Quick Links

| Issue | Where to Find Help |
|-------|-------------------|
| Installation problems | WINDOWS_SETUP.md or GETTING_STARTED.md → Troubleshooting |
| Out of memory | GETTING_STARTED.md → "Performance Tips" |
| CUDA/GPU issues | WINDOWS_SETUP.md or test_utils.py → Run tests |
| API not working | README.md → "API Endpoints" section |
| Model not loading | GETTING_STARTED.md → "Module Not Found" |
| Slow inference | README.md → "Performance Optimization" |

---

## 💾 File Dependencies

```
main.py
├─ cli.py
├─ api.py
├─ train.py
├─ examples.py
└─ quickstart.py

train.py
├─ data_loader.py
├─ config.py
└─ transformers (from requirements.txt)

evaluate.py
├─ metrics.py
├─ transformers
└─ torch

data_loader.py
├─ transformers
├─ datasets
└─ config.py

cli.py & api.py
├─ transformers
└─ torch
```

---

## 📋 Checklist: Before You Start

- [ ] Python 3.8+ installed (`python --version`)
- [ ] In project directory (`cd "New folder (2)"`)
- [ ] Read this INDEX.md
- [ ] Read GETTING_STARTED.md
- [ ] Create virtual environment (recommended)
- [ ] Install dependencies (`pip install -r requirements.txt`)
- [ ] Run tests (`python test_utils.py`)
- [ ] Try main menu (`python main.py`)

---

## 🚀 Recommended Order

1. **First time?** → `GETTING_STARTED.md`
2. **Setup issues?** → `WINDOWS_SETUP.md`
3. **Want to try?** → `python main.py`
4. **Want examples?** → `python examples.py`
5. **Need details?** → `README.md`
6. **Have specific questions?** → Find file in table above

---

## 📞 Support Resources

In the project:
- Code docstrings - Detailed function documentation
- examples.py - Complete workflow examples
- test_utils.py - Working code examples
- All .md files - Comprehensive guides

Online:
- [Hugging Face](https://huggingface.co/)
- [PyTorch Docs](https://pytorch.org/docs)
- [Flask Docs](https://flask.palletsprojects.com/)

---

## 🎯 Key Takeaways

1. **Start with** `main.py` or `GETTING_STARTED.md`
2. **Use** `README.md` for comprehensive documentation
3. **Try** `examples.py` to see it in action
4. **Run** `python main.py` for interactive menu
5. **Check** relevant .md files for details

---

## 📝 Notes

- All files are well-documented with detailed docstrings
- Each module can be imported and used independently
- The system supports both CPU and GPU execution
- All interfaces (CLI, API, Python) work with the same models
- Configuration is centralized in config.py

---

**That's it! You have everything needed to build, train, and deploy a question answering system. Happy coding! 🚀**
