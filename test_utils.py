"""
Testing utilities for the QA system.
"""

import unittest
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from metrics import f1_score, exact_match_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestMetrics(unittest.TestCase):
    """Test metric calculations."""
    
    def test_f1_score_exact_match(self):
        """Test F1 score with exact match."""
        prediction = "Einstein was born in Germany"
        reference = "Einstein was born in Germany"
        score = f1_score(prediction, reference)
        self.assertEqual(score, 1.0)
    
    def test_f1_score_partial_match(self):
        """Test F1 score with partial match."""
        prediction = "Einstein was born"
        reference = "Einstein was born in Germany"
        score = f1_score(prediction, reference)
        self.assertGreater(score, 0)
        self.assertLess(score, 1)
    
    def test_f1_score_no_match(self):
        """Test F1 score with no match."""
        prediction = "Apple"
        reference = "Einstein was born in Germany"
        score = f1_score(prediction, reference)
        self.assertEqual(score, 0.0)
    
    def test_exact_match_true(self):
        """Test exact match - should match."""
        prediction = "Paris"
        reference = "Paris"
        score = exact_match_score(prediction, reference)
        self.assertEqual(score, 1)
    
    def test_exact_match_false(self):
        """Test exact match - should not match."""
        prediction = "Paris, France"
        reference = "Paris"
        score = exact_match_score(prediction, reference)
        self.assertEqual(score, 0)
    
    def test_normalization_case_insensitive(self):
        """Test that scoring is case insensitive."""
        score1 = f1_score("PARIS", "paris")
        score2 = f1_score("Paris", "PARIS")
        self.assertEqual(score1, 1.0)
        self.assertEqual(score2, 1.0)
    
    def test_normalization_punctuation(self):
        """Test that punctuation is normalized."""
        score = f1_score("Einstein.", "Einstein")
        self.assertEqual(score, 1.0)
    
    def test_normalization_articles(self):
        """Test that articles are removed."""
        score = f1_score("a Paris", "the Paris")
        self.assertEqual(score, 1.0)


class TestModelImport(unittest.TestCase):
    """Test model importing."""
    
    def test_bert_import(self):
        """Test BERT model can be imported."""
        try:
            tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            model = AutoModelForQuestionAnswering.from_pretrained("bert-base-uncased")
            self.assertIsNotNone(tokenizer)
            self.assertIsNotNone(model)
        except Exception as e:
            self.fail(f"Failed to import BERT: {str(e)}")
    
    def test_gpu_availability(self):
        """Test GPU availability."""
        is_available = torch.cuda.is_available()
        logger.info(f"CUDA available: {is_available}")
        if is_available:
            device_count = torch.cuda.device_count()
            logger.info(f"Device count: {device_count}")


class TestDataLoader(unittest.TestCase):
    """Test data loading utilities."""
    
    def test_imports(self):
        """Test if data loader can be imported."""
        try:
            from data_loader import SQuADDataLoader
            self.assertIsNotNone(SQuADDataLoader)
        except Exception as e:
            self.fail(f"Failed to import data loader: {str(e)}")


class TestCLI(unittest.TestCase):
    """Test CLI utilities."""
    
    def test_imports(self):
        """Test if CLI can be imported."""
        try:
            from cli import QACLIInterface
            self.assertIsNotNone(QACLIInterface)
        except Exception as e:
            self.fail(f"Failed to import CLI: {str(e)}")


class TestAPI(unittest.TestCase):
    """Test API utilities."""
    
    def test_imports(self):
        """Test if API can be imported."""
        try:
            from api import QAFlaskAPI, create_app
            self.assertIsNotNone(QAFlaskAPI)
            self.assertIsNotNone(create_app)
        except Exception as e:
            self.fail(f"Failed to import API: {str(e)}")


def run_quick_tests():
    """Run quick tests."""
    logger.info("Running quick tests...")
    
    # Test imports
    logger.info("Testing imports...")
    try:
        import torch
        import transformers
        import datasets
        from data_loader import SQuADDataLoader
        from cli import QACLIInterface
        from api import QAFlaskAPI
        from metrics import f1_score, exact_match_score
        logger.info("✓ All imports successful")
    except Exception as e:
        logger.error(f"✗ Import failed: {str(e)}")
        return False
    
    # Test metrics
    logger.info("Testing metrics...")
    try:
        score = f1_score("test", "test")
        assert score == 1.0
        logger.info("✓ Metrics working correctly")
    except Exception as e:
        logger.error(f"✗ Metrics test failed: {str(e)}")
        return False
    
    # Test GPU
    logger.info("Testing GPU...")
    is_available = torch.cuda.is_available()
    logger.info(f"GPU Available: {is_available}")
    if is_available:
        logger.info(f"Device: {torch.cuda.get_device_name(0)}")
    
    return True


if __name__ == '__main__':
    # Run quick tests first
    success = run_quick_tests()
    
    if success:
        # Run full test suite
        logger.info("\nRunning full test suite...")
        unittest.main(argv=[''], verbosity=2, exit=False)
    else:
        logger.error("Quick tests failed, skipping full test suite")
