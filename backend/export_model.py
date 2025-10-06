"""
Export trained model for production deployment
"""
import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from app.core.logging import setup_logging


# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


def export_model(
    model_path: str,
    output_path: str,
    export_format: str = "pytorch"
) -> None:
    """
    Export trained model for production deployment
    
    Args:
        model_path: Path to trained model directory
        output_path: Path to export model
        export_format: Export format ("pytorch", "torchscript", "onnx")
    """
    
    model_dir = Path(model_path)
    output_dir = Path(output_path)
    
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Exporting model from {model_path} to {output_path}")
    logger.info(f"Export format: {export_format}")
    
    # Load model and tokenizer
    logger.info("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Set to evaluation mode
    model.eval()
    
    if export_format == "pytorch":
        # Simple PyTorch export (copy model files)
        logger.info("Exporting as PyTorch model...")
        
        # Copy model files
        shutil.copytree(model_path, output_dir, dirs_exist_ok=True)
        
        # Save model info
        model_info = {
            "model_type": "pytorch",
            "model_name": model.config.name_or_path,
            "num_labels": model.config.num_labels,
            "labels": model.config.id2label,
            "export_format": export_format
        }
        
    elif export_format == "torchscript":
        # TorchScript export
        logger.info("Exporting as TorchScript model...")
        
        # Create dummy input for tracing
        dummy_input = tokenizer(
            "This is a test sentence",
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Trace model
        traced_model = torch.jit.trace(model, tuple(dummy_input.values()))
        
        # Save traced model
        traced_model.save(output_dir / "model.pt")
        
        # Copy tokenizer
        tokenizer.save_pretrained(output_dir)
        
        # Save model info
        model_info = {
            "model_type": "torchscript",
            "model_name": model.config.name_or_path,
            "num_labels": model.config.num_labels,
            "labels": model.config.id2label,
            "export_format": export_format,
            "input_shape": {k: v.shape for k, v in dummy_input.items()}
        }
        
    elif export_format == "onnx":
        # ONNX export
        logger.info("Exporting as ONNX model...")
        
        try:
            import torch.onnx
            
            # Create dummy input
            dummy_input = tokenizer(
                "This is a test sentence",
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )
            
            # Export to ONNX
            torch.onnx.export(
                model,
                tuple(dummy_input.values()),
                output_dir / "model.onnx",
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch_size"},
                    "attention_mask": {0: "batch_size"},
                    "logits": {0: "batch_size"}
                }
            )
            
            # Copy tokenizer
            tokenizer.save_pretrained(output_dir)
            
            # Save model info
            model_info = {
                "model_type": "onnx",
                "model_name": model.config.name_or_path,
                "num_labels": model.config.num_labels,
                "labels": model.config.id2label,
                "export_format": export_format,
                "opset_version": 11
            }
            
        except ImportError:
            raise ImportError("ONNX export requires torch.onnx. Install with: pip install onnx")
    
    else:
        raise ValueError(f"Unsupported export format: {export_format}")
    
    # Save model metadata
    with open(output_dir / "model_info.json", "w") as f:
        json.dump(model_info, f, indent=2)
    
    # Save model size info
    model_size = sum(p.numel() * p.element_size() for p in model.parameters())
    logger.info(f"Model size: {model_size / 1e6:.1f} MB")
    
    # Test exported model
    logger.info("Testing exported model...")
    test_text = "I am feeling happy today"
    
    if export_format == "pytorch":
        # Test PyTorch model
        inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
    elif export_format == "torchscript":
        # Test TorchScript model
        traced_model = torch.jit.load(output_dir / "model.pt")
        inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = traced_model(*inputs.values())
            predictions = torch.nn.functional.softmax(outputs, dim=-1)
        
    elif export_format == "onnx":
        # Test ONNX model
        try:
            import onnxruntime as ort
            
            session = ort.InferenceSession(str(output_dir / "model.onnx"))
            inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True)
            
            onnx_inputs = {
                "input_ids": inputs["input_ids"].numpy(),
                "attention_mask": inputs["attention_mask"].numpy()
            }
            
            outputs = session.run(None, onnx_inputs)
            predictions = torch.nn.functional.softmax(torch.tensor(outputs[0]), dim=-1)
            
        except ImportError:
            logger.warning("ONNX runtime not available for testing")
            predictions = None
    
    if predictions is not None:
        predicted_class = torch.argmax(predictions, dim=-1).item()
        confidence = predictions[0][predicted_class].item()
        predicted_label = model.config.id2label[predicted_class]
        
        logger.info(f"Test prediction: {predicted_label} (confidence: {confidence:.3f})")
    
    logger.info(f"Model exported successfully to {output_path}")


def main():
    """Main export function"""
    parser = argparse.ArgumentParser(description="Export trained model for production")
    parser.add_argument("--model_path", required=True,
                       help="Path to trained model directory")
    parser.add_argument("--output_path", required=True,
                       help="Path to export model")
    parser.add_argument("--format", choices=["pytorch", "torchscript", "onnx"],
                       default="pytorch", help="Export format")
    
    args = parser.parse_args()
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Export model
    export_model(
        model_path=args.model_path,
        output_path=args.output_path,
        export_format=args.format
    )


if __name__ == "__main__":
    main()
