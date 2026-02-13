"""
Flask API for Question Answering system.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch
import logging
from pathlib import Path
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QAFlaskAPI:
    """Flask API for QA system."""
    
    def __init__(self, model_path: str = "bert-base-uncased", device: str = None):
        """Initialize Flask app and model."""
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for all routes
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading model from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Register routes
        self.setup_routes()
    
    def setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            return jsonify({
                'status': 'healthy',
                'device': self.device,
                'model_loaded': True
            })
        
        @self.app.route('/answer', methods=['POST'])
        def answer_question():
            """Answer a question given context."""
            data = request.get_json()
            
            if not data or 'context' not in data or 'question' not in data:
                return jsonify({
                    'error': 'Missing required fields: context, question'
                }), 400
            
            context = data['context']
            question = data['question']
            max_answer_length = data.get('max_answer_length', 30)
            
            try:
                result = self.extract_answer(context, question, max_answer_length)
                return jsonify(result)
            except Exception as e:
                logger.error(f"Error answering question: {str(e)}")
                return jsonify({
                    'error': str(e)
                }), 500
        
        @self.app.route('/batch_answer', methods=['POST'])
        def batch_answer():
            """Answer multiple questions."""
            data = request.get_json()
            
            if not data or 'qa_pairs' not in data:
                return jsonify({
                    'error': 'Missing required field: qa_pairs'
                }), 400
            
            qa_pairs = data['qa_pairs']
            results = []
            
            try:
                for pair in qa_pairs:
                    result = self.extract_answer(
                        pair.get('context', ''),
                        pair.get('question', ''),
                        pair.get('max_answer_length', 30)
                    )
                    results.append(result)
                
                return jsonify({
                    'total': len(qa_pairs),
                    'results': results
                })
            except Exception as e:
                logger.error(f"Error in batch processing: {str(e)}")
                return jsonify({
                    'error': str(e)
                }), 500
        
        @self.app.route('/models', methods=['GET'])
        def models_info():
            """Get model information."""
            return jsonify({
                'model_type': 'BERT for Question Answering',
                'device': self.device,
                'vocab_size': len(self.tokenizer),
                'max_position_embeddings': 512
            })
        
        @self.app.errorhandler(404)
        def not_found(error):
            """Handle 404 errors."""
            return jsonify({
                'error': 'Endpoint not found'
            }), 404
        
        @self.app.errorhandler(500)
        def server_error(error):
            """Handle 500 errors."""
            return jsonify({
                'error': 'Internal server error'
            }), 500
    
    def extract_answer(self, context: str, question: str, max_answer_length: int = 30) -> dict:
        """
        Extract answer from context.
        
        Args:
            context: Context paragraph
            question: Question
            max_answer_length: Max answer length
            
        Returns:
            Result dictionary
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
        
        with torch.no_grad():
            outputs = self.model(input_ids)
            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]
        
        start_idx = torch.argmax(start_logits).item()
        end_idx = torch.argmax(end_logits).item()
        
        if end_idx < start_idx:
            end_idx = start_idx
        
        if end_idx - start_idx > max_answer_length:
            end_idx = start_idx + max_answer_length
        
        # Decode answer
        answer_tokens = input_ids[0, start_idx:end_idx+1]
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
        
        # Get confidence
        start_prob = torch.softmax(start_logits, dim=0)[start_idx].item()
        end_prob = torch.softmax(end_logits, dim=0)[end_idx].item()
        confidence = (start_prob + end_prob) / 2
        
        return {
            'question': question,
            'answer': answer,
            'confidence': float(confidence),
            'start_position': start_idx,
            'end_position': end_idx
        }
    
    def get_app(self):
        """Get Flask app instance."""
        return self.app


def create_app(model_path: str = "bert-base-uncased", device: str = None):
    """Factory function to create Flask app."""
    api = QAFlaskAPI(model_path, device)
    return api.get_app()


def main():
    """Run Flask API server."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Question Answering Flask API')
    parser.add_argument(
        '--model_path',
        type=str,
        default='bert-base-uncased',
        help='Path to fine-tuned model or pretrained model name'
    )
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='Host to bind to'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=5000,
        help='Port to bind to'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Run in debug mode'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda or cpu)'
    )
    
    args = parser.parse_args()
    
    app = create_app(args.model_path, args.device)
    
    logger.info(f"Starting Flask API on {args.host}:{args.port}")
    logger.info("Available endpoints:")
    logger.info("  GET  /health - Health check")
    logger.info("  POST /answer - Answer single question")
    logger.info("  POST /batch_answer - Answer multiple questions")
    logger.info("  GET  /models - Model information")
    
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        use_reloader=False  # Prevent model loading twice
    )


if __name__ == "__main__":
    main()
