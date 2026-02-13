#!/usr/bin/env python
"""
Main entry point for the Question Answering System.
Provides an interactive menu for different operations.
"""

import sys
import subprocess
from pathlib import Path


def print_banner():
    """Print welcome banner."""
    banner = """
    ╔════════════════════════════════════════════════════════════════════╗
    ║                                                                    ║
    ║      Context-Aware Question Answering System (BERT + PyTorch)     ║
    ║                                                                    ║
    ║  Fine-tuned for SQuAD-like datasets with interactive CLI & API    ║
    ║                                                                    ║
    ╚════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_menu():
    """Print main menu."""
    menu = """
    Main Menu:
    ─────────────────────────────────────────
    
    1. Install Dependencies
    2. Run Tests
    3. Answer a Question (CLI)
    4. Interactive Mode
    5. Start Flask API Server
    6. Run Examples
    7. Train New Model
    8. Evaluate Model
    9. View Documentation
    0. Exit
    
    ─────────────────────────────────────────
    """
    print(menu)


def install_dependencies():
    """Install required packages."""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'],
            check=True
        )
        print("✓ Dependencies installed successfully!")
    except subprocess.CalledProcessError:
        print("✗ Failed to install dependencies")


def run_tests():
    """Run system tests."""
    print("\n🧪 Running tests...")
    try:
        subprocess.run([sys.executable, 'test_utils.py'], check=True)
    except subprocess.CalledProcessError:
        print("✗ Tests failed")


def answer_question():
    """Answer a single question via CLI."""
    print("\n❓ Question Answering Mode")
    print("─" * 50)
    
    context = input("Enter context paragraph:\n> ").strip()
    if not context:
        print("✗ Context cannot be empty")
        return
    
    question = input("\nEnter your question:\n> ").strip()
    if not question:
        print("✗ Question cannot be empty")
        return
    
    print("\n⏳ Processing...")
    try:
        subprocess.run([
            sys.executable, 'cli.py',
            '--context', context,
            '--question', question
        ], check=True)
    except subprocess.CalledProcessError:
        print("✗ Failed to process question")


def interactive_mode():
    """Start interactive CLI mode."""
    print("\n💬 Starting Interactive Mode...")
    print("─" * 50)
    try:
        subprocess.run([sys.executable, 'cli.py', '--interactive'], check=True)
    except KeyboardInterrupt:
        print("\n✗ Interrupted by user")
    except subprocess.CalledProcessError:
        print("✗ Failed to start interactive mode")


def start_api_server():
    """Start Flask API server."""
    print("\n🚀 Starting Flask API Server")
    print("─" * 50)
    
    port = input("Enter port (default 5000): ").strip() or "5000"
    
    try:
        print(f"✓ Server starting on http://localhost:{port}")
        print("Press Ctrl+C to stop\n")
        subprocess.run([
            sys.executable, 'api.py',
            '--port', port
        ])
    except KeyboardInterrupt:
        print("\n✓ Server stopped")
    except subprocess.CalledProcessError:
        print("✗ Failed to start API server")


def run_examples():
    """Run example demonstrations."""
    print("\n📚 Running Examples")
    print("─" * 50)
    try:
        subprocess.run([sys.executable, 'examples.py'], check=True)
    except subprocess.CalledProcessError:
        print("✗ Failed to run examples")


def train_model():
    """Start model training."""
    print("\n💋 Model Training")
    print("─" * 50)
    print("Note: Training requires GPU for reasonable speed")
    print("This will download and process the SQuAD dataset\n")
    
    confirm = input("Continue with training? (y/n): ").strip().lower()
    if confirm != 'y':
        print("✗ Training cancelled")
        return
    
    try:
        print("⏳ Starting training...")
        subprocess.run([sys.executable, 'train.py'], check=True)
    except KeyboardInterrupt:
        print("\n✗ Training interrupted by user")
    except subprocess.CalledProcessError:
        print("✗ Training failed")


def evaluate_model():
    """Evaluate trained model."""
    print("\n📊 Model Evaluation")
    print("─" * 50)
    
    model_path = input("Enter model path (default: ./qa_model_outputs/final_model): ").strip()
    if not model_path:
        model_path = "./qa_model_outputs/final_model"
    
    if not Path(model_path).exists():
        print(f"✗ Model not found at {model_path}")
        return
    
    try:
        print("⏳ Evaluating model...")
        subprocess.run([sys.executable, 'evaluate.py'], check=True)
    except subprocess.CalledProcessError:
        print("✗ Evaluation failed")


def view_documentation():
    """Display documentation info."""
    doc_files = {
        '1': ('README.md', 'Main Documentation'),
        '2': ('GETTING_STARTED.md', 'Getting Started Guide'),
        '3': ('config.py', 'Configuration Reference'),
    }
    
    print("\n📖 Documentation")
    print("─" * 50)
    
    for key, (file, title) in doc_files.items():
        status = "✓" if Path(file).exists() else "✗"
        print(f"{key}. {status} {title} ({file})")
    
    print("0. Back to main menu")
    
    choice = input("\nSelect file to view: ").strip()
    
    if choice in doc_files:
        file_path = doc_files[choice][0]
        if Path(file_path).exists():
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Display first 100 lines
            lines = content.split('\n')[:100]
            for line in lines:
                print(line)
            
            if len(content.split('\n')) > 100:
                print("\n... (truncated, see full file for complete content)")
        else:
            print(f"✗ File not found: {file_path}")
    elif choice == '0':
        pass
    else:
        print("✗ Invalid selection")


def main():
    """Main menu loop."""
    print_banner()
    
    while True:
        print_menu()
        
        choice = input("Select an option (0-9): ").strip()
        
        if choice == '1':
            install_dependencies()
        elif choice == '2':
            run_tests()
        elif choice == '3':
            answer_question()
        elif choice == '4':
            interactive_mode()
        elif choice == '5':
            start_api_server()
        elif choice == '6':
            run_examples()
        elif choice == '7':
            train_model()
        elif choice == '8':
            evaluate_model()
        elif choice == '9':
            view_documentation()
        elif choice == '0':
            print("\n👋 Thank you for using QA System. Goodbye!\n")
            break
        else:
            print("✗ Invalid option. Please try again.\n")
        
        # Pause before showing menu again
        input("\nPress Enter to continue...")
        print("\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Application interrupted. Goodbye!\n")
    except Exception as e:
        print(f"\n✗ Error: {str(e)}\n")
        sys.exit(1)
