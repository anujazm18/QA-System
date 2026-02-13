"""
CLI interface for Question Answering system.
"""

import argparse
import logging
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QACLIInterface:
    """Command-line interface for QA system."""
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize CLI interface.
        
        Args:
            model_path: Path to model
            device: Device to use
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading model from {model_path} on {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
    
    def answer_question(
        self,
        context: str,
        question: str,
        max_answer_length: int = 30,
        top_k: int = 3
    ) -> dict:
        """
        Answer a question given context.
        
        Args:
            context: Context paragraph
            question: Question to answer
            max_answer_length: Maximum answer length
            top_k: Return top-k predictions
            
        Returns:
            Dictionary with answer and confidence
        """
        inputs = self.tokenizer(
            question,
            context,
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]
        
        # Get top-k predictions
        start_indices = torch.topk(start_logits, min(top_k, len(start_logits)))[1]
        end_indices = torch.topk(end_logits, min(top_k, len(end_logits)))[1]
        
        answers = []
        for start_idx in start_indices:
            for end_idx in end_indices:
                if end_idx < start_idx:
                    continue
                
                if end_idx - start_idx > max_answer_length:
                    continue
                
                # Decode tokens
                answer_tokens = input_ids[0, start_idx:end_idx+1]
                answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
                
                # Get confidence
                start_prob = torch.softmax(start_logits, dim=0)[start_idx].item()
                end_prob = torch.softmax(end_logits, dim=0)[end_idx].item()
                confidence = (start_prob + end_prob) / 2
                
                answers.append({
                    'text': answer,
                    'confidence': confidence,
                    'start_idx': start_idx.item(),
                    'end_idx': end_idx.item()
                })
        
        # Sort by confidence and return top-k
        answers = sorted(answers, key=lambda x: x['confidence'], reverse=True)[:top_k]
        
        return {
            'question': question,
            'context': context,
            'answers': answers,
            'top_answer': answers[0]['text'] if answers else "No answer found"
        }
    
    def interactive_mode(self):
        """Start interactive Q&A mode."""
        print("\n" + "="*70)
        print("Question Answering System - Interactive Mode")
        print("="*70)
        print("Enter 'exit' to quit\n")
        
        context = ""
        
        while True:
            # Get context
            if not context:
                print("Enter context paragraph (or 'skip' to use previous):")
                context_input = input("> ").strip()
                
                if context_input.lower() == 'skip' and context:
                    pass
                elif context_input.lower() == 'skip':
                    print("No previous context available. Please enter context.")
                    continue
                elif context_input.lower() == 'exit':
                    break
                else:
                    context = context_input
            
            # Get questions
            print(f"\nContext: {context[:100]}..." if len(context) > 100 else f"Context: {context}")
            print("Enter question (or 'new_context' for new paragraph, 'exit' to quit):")
            
            question = input("> ").strip()
            
            if question.lower() == 'exit':
                break
            elif question.lower() == 'new_context':
                context = ""
                continue
            elif not question:
                print("Please enter a valid question.")
                continue
            
            # Get answer
            result = self.answer_question(context, question)
            
            print("\n" + "-"*70)
            print(f"Question: {result['question']}")
            print(f"\nTop Answer: {result['top_answer']}")
            print(f"Confidence: {result['answers'][0]['confidence']:.4f}" if result['answers'] else "")
            
            if len(result['answers']) > 1:
                print("\nAlternative Answers:")
                for i, ans in enumerate(result['answers'][1:3], 1):
                    print(f"  {i}. {ans['text']} (confidence: {ans['confidence']:.4f})")
            
            print("-"*70 + "\n")
    
    def batch_evaluate(self, qa_pairs: list) -> dict:
        """
        Evaluate multiple Q&A pairs.
        
        Args:
            qa_pairs: List of {'context': ..., 'question': ..., 'reference': ...}
            
        Returns:
            Evaluation results
        """
        correct = 0
        
        results = []
        for pair in qa_pairs:
            result = self.answer_question(pair['context'], pair['question'])
            top_answer = result['top_answer'].lower().strip()
            reference = pair.get('reference', '').lower().strip()
            
            is_correct = top_answer in reference or reference in top_answer
            correct += int(is_correct)
            
            results.append({
                'question': pair['question'],
                'predicted': top_answer,
                'reference': reference,
                'correct': is_correct,
                'confidence': result['answers'][0]['confidence'] if result['answers'] else 0
            })
        
        accuracy = correct / len(qa_pairs) if qa_pairs else 0
        
        return {
            'total': len(qa_pairs),
            'correct': correct,
            'accuracy': accuracy,
            'results': results
        }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description='Question Answering System CLI')
    parser.add_argument(
        '--model_path',
        type=str,
        default='bert-base-uncased',
        help='Path to fine-tuned model or pretrained model name'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda or cpu)'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    parser.add_argument(
        '--context',
        type=str,
        help='Context paragraph'
    )
    parser.add_argument(
        '--question',
        type=str,
        help='Question to answer'
    )
    
    args = parser.parse_args()
    
    # Initialize interface
    qa_cli = QACLIInterface(args.model_path, args.device)
    
    if args.interactive:
        qa_cli.interactive_mode()
    elif args.context and args.question:
        result = qa_cli.answer_question(args.context, args.question)
        print("\n" + "="*70)
        print(f"Question: {result['question']}")
        print(f"\nAnswer: {result['top_answer']}")
        if result['answers']:
            print(f"Confidence: {result['answers'][0]['confidence']:.4f}")
        print("="*70)
    else:
        print("Please provide either --interactive flag or both --context and --question")
        parser.print_help()


if __name__ == "__main__":
    main()
