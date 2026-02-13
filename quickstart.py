"""
Quick start script for the QA system.
Usage: python quickstart.py [--option value]
"""

import argparse
import subprocess
import sys
from pathlib import Path

COMMANDS = {
    'install': {
        'description': 'Install dependencies',
        'command': [sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt']
    },
    'cli-interactive': {
        'description': 'Start interactive CLI mode',
        'command': [sys.executable, 'cli.py', '--interactive']
    },
    'cli-demo': {
        'description': 'Run CLI demo',
        'command': [
            sys.executable, 'cli.py',
            '--context', 'Albert Einstein was born in Germany in 1879',
            '--question', 'Where was Einstein born?'
        ]
    },
    'api-start': {
        'description': 'Start Flask API server',
        'command': [sys.executable, 'api.py', '--port', '5000']
    },
    'examples': {
        'description': 'Run example demonstrations',
        'command': [sys.executable, 'examples.py']
    },
    'train-demo': {
        'description': 'Train model on sample data (demo)',
        'command': [sys.executable, 'train.py']
    },
    'test-import': {
        'description': 'Test if all modules can be imported',
        'command': [sys.executable, '-c', """
import torch
import transformers
import datasets
print('✓ All dependencies imported successfully')
print(f'  PyTorch: {torch.__version__}')
print(f'  Transformers: {transformers.__version__}')
print(f'  GPU Available: {torch.cuda.is_available()}')
"""]
    }
}


def main():
    parser = argparse.ArgumentParser(
        description='Quick start script for QA system',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available commands:
  install         - Install dependencies
  test-import     - Test dependency imports
  cli-demo        - Run single question demo
  cli-interactive - Start interactive mode
  api-start       - Start Flask API server
  examples        - Run all examples
  train-demo      - Train on sample data

Examples:
  python quickstart.py install
  python quickstart.py test-import
  python quickstart.py cli-demo
  python quickstart.py cli-interactive
        """
    )
    
    parser.add_argument(
        'command',
        nargs='?',
        choices=COMMANDS.keys(),
        help='Command to run'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available commands'
    )
    
    args = parser.parse_args()
    
    if args.list or not args.command:
        print('Available Commands:')
        print('-' * 50)
        for cmd, info in COMMANDS.items():
            print(f'{cmd:20} - {info["description"]}')
        return
    
    if args.command not in COMMANDS:
        print(f'Unknown command: {args.command}')
        parser.print_help()
        return
    
    cmd_info = COMMANDS[args.command]
    print(f'Running: {cmd_info["description"]}')
    print(f'Command: {" ".join(cmd_info["command"])}')
    print('-' * 50)
    
    try:
        subprocess.run(cmd_info['command'], check=True)
        print('-' * 50)
        print('✓ Command completed successfully')
    except subprocess.CalledProcessError as e:
        print(f'✗ Command failed with exit code {e.returncode}')
        sys.exit(1)
    except KeyboardInterrupt:
        print('\n✗ Command interrupted by user')
        sys.exit(1)


if __name__ == '__main__':
    main()
