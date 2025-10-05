#!/usr/bin/env python3
"""
Configuration loader for SemViQA pipeline
"""

import yaml
import os
from typing import Dict, Any

def load_config(config_path: str = "pipeline_config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    if not os.path.exists(config_path):
        print(f"Warning: Configuration file {config_path} not found. Using default configuration.")
        return get_default_config()
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Validate configuration
        config = validate_config(config)
        print(f"✅ Configuration loaded from {config_path}")
        return config
        
    except Exception as e:
        print(f"Error loading configuration: {e}")
        print("Using default configuration.")
        return get_default_config()

def get_default_config() -> Dict[str, Any]:
    """Get default configuration"""
    return {
        "data": {
            "public_dataset": "anthiendinh/dsc-2025-public-test",
            "private_dataset": "anthiendinh/private-en",
            "train_file": "vihallu-train.csv",
            "public_test_file": "vihallu-public-test.csv",
            "private_test_file": "vihallu-private-test.csv"
        },
        "models": {
            "evidence_qa": "SemViQA/qatc-infoxlm-viwikifc",
            "binary_classification": "SemViQA/bc-infoxlm-viwikifc",
            "three_class_classification": "SemViQA/tc-infoxlm-viwikifc"
        },
        "label_mapping": {
            "SUPPORTED": "no",
            "REFUTED": "intrinsic",
            "NEI": "extrinsic"
        },
        "training": {
            "learning_rate": 3e-5,
            "epochs": 10,
            "batch_size": 8,
            "max_length": 256,
            "dropout": 0.3,
            "patience": 5,
            "accumulation_steps": 1,
            "loss_type": "ce",
            "is_pretrained": True,
            "num_classes": 3
        },
        "semviqa": {
            "evidence_threshold": 0.5,
            "length_ratio_threshold": 0.6,
            "is_qatc_faster": False
        },
        "output": {
            "base_dir": "./semviqa_output",
            "model_dir": "finetuned_model",
            "predictions_file": "private_test_predictions.csv",
            "fixed_data_file": "fixed_test_data.csv",
            "training_data_file": "training_data.csv"
        },
        "wandb": {
            "project": "semviqa-pipeline",
            "entity": None,
            "log_artifacts": True,
            "log_confusion_matrix": True,
            "log_model_checkpoints": True
        },
        "hardware": {
            "device": "auto",
            "num_workers": 2,
            "mixed_precision": False
        },
        "logging": {
            "level": "INFO",
            "log_to_file": True,
            "log_file": "pipeline.log"
        }
    }

def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and fix configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Validated configuration dictionary
    """
    default_config = get_default_config()
    
    # Ensure all required sections exist
    for section in default_config.keys():
        if section not in config:
            config[section] = default_config[section]
            print(f"Added missing section: {section}")
    
    # Validate specific values
    if config["training"]["learning_rate"] <= 0:
        print("Warning: Learning rate must be positive. Using default value.")
        config["training"]["learning_rate"] = default_config["training"]["learning_rate"]
    
    if config["training"]["epochs"] <= 0:
        print("Warning: Epochs must be positive. Using default value.")
        config["training"]["epochs"] = default_config["training"]["epochs"]
    
    if config["training"]["batch_size"] <= 0:
        print("Warning: Batch size must be positive. Using default value.")
        config["training"]["batch_size"] = default_config["training"]["batch_size"]
    
    if config["training"]["max_length"] <= 0:
        print("Warning: Max length must be positive. Using default value.")
        config["training"]["max_length"] = default_config["training"]["max_length"]
    
    return config

def print_config(config: Dict[str, Any]):
    """Print configuration in a readable format"""
    print("📋 Pipeline Configuration:")
    print("=" * 50)
    
    for section, values in config.items():
        print(f"\n🔧 {section.upper()}:")
        if isinstance(values, dict):
            for key, value in values.items():
                print(f"  {key}: {value}")
        else:
            print(f"  {values}")
    
    print("=" * 50)

def save_config(config: Dict[str, Any], config_path: str = "pipeline_config.yaml"):
    """
    Save configuration to YAML file
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    try:
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
        print(f"✅ Configuration saved to {config_path}")
    except Exception as e:
        print(f"Error saving configuration: {e}")

if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    print_config(config)
