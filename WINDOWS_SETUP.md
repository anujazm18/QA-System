# Windows Setup Guide

Complete setup instructions for Windows systems.

## Prerequisites

- Windows 10/11
- Python 3.8 or higher (check with `python --version`)
- Git (optional, for version control)
- NVIDIA GPU (optional, but recommended for training)

## Step 1: Install Python

1. Download from https://www.python.org/
2. During installation, **check "Add Python to PATH"**
3. Choose "Install Now" or customize for optimization
4. Verify installation:
```powershell
python --version
pip --version
```

## Step 2: Create Virtual Environment (Recommended)

### Option A: Using venv (Built-in)

```powershell
# Navigate to project directory
cd "C:\Users\Admin\Desktop\New folder (2)"

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# If you get execution policy error, run:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Option B: Using Conda (If installed)

```powershell
# Create environment
conda create -n qa_system python=3.10

# Activate environment
conda activate qa_system
```

## Step 3: Install Dependencies

```powershell
# Make sure virtual environment is activated
pip install --upgrade pip setuptools wheel

# Install requirements
pip install -r requirements.txt
```

### For NVIDIA GPU (CUDA Support)

```powershell
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Then install other requirements
pip install -r requirements.txt
```

**Note**: Replace `cu118` with your CUDA version (cu116, cu117, cu118, cu119)

## Step 4: Verify Installation

```powershell
python test_utils.py
```

Expected output:
- All imports successful
- GPU availability status
- Test results

## Step 5: Quick Test

```powershell
# Answer a sample question
python cli.py --context "Paris is the capital of France" --question "What is the capital of France?"

# Or start interactive mode
python cli.py --interactive
```

## Common Issues & Solutions

### Issue 1: "Python not found" or "pip not found"
**Solution**: 
- Reinstall Python and check "Add Python to PATH"
- Or use full path: `C:\Python310\python.exe`

### Issue 2: Virtual environment activation fails
**Solution**:
- If using PowerShell: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
- Use Command Prompt instead: `venv\Scripts\activate.bat`

### Issue 3: Permission denied error
**Solution**:
- Run Command Prompt as Administrator
- Or use: `python -m pip install --user -r requirements.txt`

### Issue 4: CUDA out of memory
**Solution**:
- Reduce batch size in config.py
- Or use CPU only: `python cli.py --device cpu`

### Issue 5: Package installation fails
**Solution**:
```powershell
# Update pip
python -m pip install --upgrade pip

# Clear pip cache
pip cache purge

# Try installing again
pip install -r requirements.txt
```

## GPU Setup (Optional)

### Check for NVIDIA GPU

```powershell
# Check GPU
nvidia-smi
```

If command not found or no GPU, skip GPU setup.

### Install CUDA (Optional for GPU)

1. Download CUDA from https://developer.nvidia.com/cuda-toolkit
2. Install CUDA Toolkit
3. Install cuDNN (optional, for better performance)
4. Update PATH in System Environment Variables
5. Reinstall PyTorch with GPU support:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Project Structure After Setup

```
C:\Users\Admin\Desktop\New folder (2)\
├── venv\                  # Virtual environment (if created)
├── data_loader.py
├── train.py
├── evaluate.py
├── cli.py
├── api.py
├── main.py
├── examples.py
├── requirements.txt
├── README.md
└── ... (other files)
```

## Running the System

### Method 1: Interactive Menu
```powershell
python main.py
```

### Method 2: Command-line Q&A
```powershell
python cli.py --context "Your context" --question "Your question"
```

### Method 3: Interactive Mode
```powershell
python cli.py --interactive
```

### Method 4: Flask API
```powershell
# Terminal 1
python api.py

# Terminal 2
# Use curl or Python requests
curl -X POST http://localhost:5000/answer ^
  -H "Content-Type: application/json" ^
  -d "{\"context\":\"Paris is France\",\"question\":\"Where is Paris?\"}"
```

### Method 5: Train Custom Model
```powershell
python train.py
```

## Using Virtual Environment

### To activate:
```powershell
# PowerShell
.\venv\Scripts\Activate.ps1

# Command Prompt
venv\Scripts\activate.bat
```

### To deactivate:
```powershell
deactivate
```

## Updating Dependencies

```powershell
pip install -r requirements.txt --upgrade
```

## Uninstalling

To completely remove the project:

```powershell
# Remove virtual environment
rmdir /s venv

# Or delete the entire folder
rmdir /s "New folder (2)"
```

## Performance Tips for Windows

1. **Disable Windows Updates** during training
2. **Use SSD** for better I/O performance
3. **Close unnecessary programs** to free memory
4. **Monitor GPU usage** with `nvidia-smi -l`

## Monitoring Resources

### Check GPU Usage
```powershell
# Watch GPU usage
nvidia-smi -l 1
```

### Check Memory Usage
```powershell
# In PowerShell
Get-Process | Sort-Object -Property WorkingSet -Descending | Select-Object -First 10 Name, WorkingSet
```

## Windows Defender Exclusion (Optional)

For faster performance, add project folder to Windows Defender exclusions:
1. Windows Security → Virus & threat protection
2. Manage settings
3. Add exclusions
4. Choose folder: `C:\Users\Admin\Desktop\New folder (2)`

## Troubleshooting Path Issues

If you get path errors, use raw strings in Python:
```python
# Wrong
path = "C:\Users\Admin\Desktop\model"

# Correct
path = r"C:\Users\Admin\Desktop\model"
# or
path = "C:\\Users\\Admin\\Desktop\\model"
```

## Next Steps

1. ✅ Create virtual environment
2. ✅ Install dependencies
3. ✅ Run tests
4. ✅ Try examples
5. ✅ Read documentation
6. ✅ Train custom model
7. ✅ Deploy API

## Contact & Support

- Check README.md for detailed documentation
- Run examples.py for demonstrations
- Check test_utils.py to verify setup
- Use main.py for interactive menu

---

**Now you're ready to use the QA system! Start with:**
```powershell
python main.py
```
