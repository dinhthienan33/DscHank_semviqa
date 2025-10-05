#!/usr/bin/env python3
"""
Test script for SemViQA pipeline
"""

import sys
import os
sys.path.append('SemViQA')

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print("✅ PyTorch imported successfully")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✅ Pandas imported successfully")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        import kagglehub
        print("✅ KaggleHub imported successfully")
    except ImportError as e:
        print(f"❌ KaggleHub import failed: {e}")
        return False
    
    try:
        import wandb
        print("✅ WandB imported successfully")
    except ImportError as e:
        print(f"❌ WandB import failed: {e}")
        return False
    
    try:
        from semviqa.pipeline import SemViQAPipeline
        print("✅ SemViQA pipeline imported successfully")
    except ImportError as e:
        print(f"❌ SemViQA pipeline import failed: {e}")
        return False
    
    try:
        from semviqa.tvc.model import ClaimModelForClassification
        print("✅ SemViQA model imported successfully")
    except ImportError as e:
        print(f"❌ SemViQA model import failed: {e}")
        return False
    
    return True

def test_pipeline_initialization():
    """Test if the pipeline can be initialized"""
    print("\nTesting pipeline initialization...")
    
    try:
        from semviqa_pipeline import SemViQAPipelineCustom
        
        # Test with minimal config
        pipeline = SemViQAPipelineCustom(
            model_evidence_QA="SemViQA/qatc-infoxlm-viwikifc",
            model_bc="SemViQA/bc-infoxlm-viwikifc", 
            model_tc="SemViQA/tc-infoxlm-viwikifc"
        )
        print("✅ Pipeline initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Pipeline initialization failed: {e}")
        return False

def test_label_mapping():
    """Test label mapping functionality"""
    print("\nTesting label mapping...")
    
    try:
        from semviqa_pipeline import SemViQAPipelineCustom
        
        pipeline = SemViQAPipelineCustom()
        
        # Test mapping
        test_mappings = [
            ('SUPPORTED', 'no'),
            ('REFUTED', 'intrinsic'),
            ('NEI', 'extrinsic')
        ]
        
        for original, expected in test_mappings:
            result = pipeline.label_mapping.get(original)
            if result == expected:
                print(f"✅ {original} -> {result}")
            else:
                print(f"❌ {original} -> {result} (expected {expected})")
                return False
        
        return True
    except Exception as e:
        print(f"❌ Label mapping test failed: {e}")
        return False

def test_data_structure():
    """Test data structure creation"""
    print("\nTesting data structure...")
    
    try:
        import pandas as pd
        
        # Create sample data
        sample_data = pd.DataFrame({
            'claim': ['Test claim 1', 'Test claim 2'],
            'context': ['Test context 1', 'Test context 2'],
            'label': ['SUPPORTED', 'REFUTED']
        })
        
        print("✅ Sample data created successfully")
        print(f"   Shape: {sample_data.shape}")
        print(f"   Columns: {list(sample_data.columns)}")
        
        return True
    except Exception as e:
        print(f"❌ Data structure test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Running SemViQA Pipeline Tests")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Pipeline Initialization", test_pipeline_initialization),
        ("Label Mapping", test_label_mapping),
        ("Data Structure", test_data_structure)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n🔍 {test_name}")
        print("-" * 30)
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Pipeline is ready to use.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
