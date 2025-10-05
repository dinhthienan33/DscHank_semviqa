#!/usr/bin/env python3
"""
Simple script to run the SemViQA pipeline
"""

import os
import sys
from semviqa_pipeline import SemViQAPipelineCustom

def main():
    """Run the SemViQA pipeline with default settings"""
    
    print("🚀 Starting SemViQA Pipeline...")
    print("=" * 50)
    
    # Configuration
    config = {
        "output_dir": "./semviqa_output",
        "model_evidence_QA": "SemViQA/qatc-infoxlm-viwikifc",
        "model_bc": "SemViQA/bc-infoxlm-viwikifc", 
        "model_tc": "SemViQA/tc-infoxlm-viwikifc",
        "thres_evidence": 0.5,
        "length_ratio_threshold": 0.6,
        "learning_rate": 3e-5,
        "epochs": 10,
        "batch_size": 8,
        "max_length": 256
    }
    
    print("📋 Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 50)
    
    try:
        # Initialize pipeline
        pipeline = SemViQAPipelineCustom(
            model_evidence_QA=config["model_evidence_QA"],
            model_bc=config["model_bc"],
            model_tc=config["model_tc"],
            thres_evidence=config["thres_evidence"],
            length_ratio_threshold=config["length_ratio_threshold"]
        )
        
        # Run pipeline
        results = pipeline.run_full_pipeline(config["output_dir"])
        
        print("\n✅ Pipeline completed successfully!")
        print("=" * 50)
        print("📊 Results Summary:")
        print(f"  Fixed test data samples: {len(results['fixed_test_data'])}")
        print(f"  Training data samples: {len(results['training_data'])}")
        print(f"  Private test predictions: {len(results['predictions'])}")
        print(f"  Model saved to: {results['model_path']}")
        
        print("\n📈 Label Distribution (Fixed Test Data):")
        print(results['fixed_test_data']['fixed_label'].value_counts())
        
        print("\n🎯 Final Predictions Distribution:")
        print(results['predictions']['predicted_label'].value_counts())
        
    except Exception as e:
        print(f"❌ Error running pipeline: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
