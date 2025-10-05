# SemViQA Pipeline - Complete Implementation

## 🎯 Overview

This implementation provides a complete pipeline for Vietnamese fact-checking using the SemViQA framework with the following features:

1. **Label Mapping**: Converts SemViQA labels (Supported/Refuted/NEI) to custom labels (intrinsic/no/extrinsic)
2. **Inference Pipeline**: Downloads test data and makes predictions using pre-trained SemViQA models
3. **Fine-tuning**: Fine-tunes the model using three-class classification
4. **WandB Integration**: Comprehensive logging and model artifact saving
5. **Private Test Prediction**: Makes predictions on private test data after fine-tuning

## 📁 Files Created

### Core Pipeline Files
- `semviqa_pipeline.py` - Main pipeline implementation
- `semviqa_training_with_wandb.py` - Enhanced training script with wandb logging
- `run_semviqa_pipeline.py` - Simple runner script
- `test_pipeline.py` - Test script to verify installation

### Configuration Files
- `pipeline_config.yaml` - YAML configuration file
- `config_loader.py` - Configuration loader utility
- `semviqa_pipeline_requirements.txt` - Required packages

### Documentation
- `SEMVIQA_PIPELINE_README.md` - Detailed documentation
- `README_PIPELINE.md` - This summary file

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r semviqa_pipeline_requirements.txt

# Make sure SemViQA directory is in your project root
# (It should be there based on your project structure)
```

### 2. Test Installation

```bash
python test_pipeline.py
```

### 3. Run Pipeline

```bash
# Simple run with defaults
python run_semviqa_pipeline.py

# Or run with custom parameters
python semviqa_pipeline.py --output_dir ./my_output --epochs 15 --batch_size 16
```

## 🔧 Configuration

The pipeline can be configured using the `pipeline_config.yaml` file:

```yaml
# Key configurations
training:
  learning_rate: 3e-5
  epochs: 10
  batch_size: 8
  max_length: 256

models:
  evidence_qa: "SemViQA/qatc-infoxlm-viwikifc"
  binary_classification: "SemViQA/bc-infoxlm-viwikifc"
  three_class_classification: "SemViQA/tc-infoxlm-viwikifc"

label_mapping:
  SUPPORTED: "intrinsic"
  REFUTED: "no"
  NEI: "extrinsic"
```

## 📊 Pipeline Flow

```mermaid
graph TD
    A[Download Data] --> B[Load & Process Data]
    B --> C[Make Inference with SemViQA]
    C --> D[Fix Labels: Supported/Refuted/NEI → intrinsic/no/extrinsic]
    D --> E[Prepare Training Data]
    E --> F[Fine-tune Model with WandB]
    F --> G[Load Fine-tuned Model]
    G --> H[Predict on Private Test Data]
    H --> I[Save Results]
```

## 🏷️ Label Mapping

The pipeline implements the following label mapping:

| SemViQA Label | Custom Label | Description |
|---------------|--------------|-------------|
| SUPPORTED ✅ | no | Claim is supported by evidence |
| REFUTED ❌ | intrinsic | Claim is refuted by evidence |
| NEI 🤷‍♂️ | extrinsic | Not enough information |

## 📈 WandB Integration

The pipeline automatically logs:

- **Training Metrics**: Loss, accuracy, F1-score, precision, recall
- **Validation Metrics**: Same as training metrics
- **Confusion Matrices**: For best model
- **Model Artifacts**: Saved model checkpoints
- **Configuration**: All hyperparameters and settings

### WandB Setup

```bash
# Login to wandb
wandb login

# Set project name in config or command line
python semviqa_pipeline.py --wandb_project "my-semviqa-project"
```

## 📋 Output Files

After running the pipeline, you'll get:

```
semviqa_output/
├── fixed_test_data.csv          # Test data with fixed labels
├── training_data.csv            # Combined training data
├── private_test_predictions.csv # Predictions on private test
├── finetuned_model/             # Fine-tuned model directory
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer.json
│   └── training_summary.json
└── wandb/                       # WandB logs (if enabled)
```

## 🔍 Key Features

### 1. Automatic Data Download
- Downloads public test data from `anthiendinh/dsc-2025-public-test`
- Downloads private test data from `anthiendinh/private-en`

### 2. Intelligent Label Mapping
- Uses SemViQA to predict labels on test data
- Maps predictions to custom label scheme
- Combines with original training data for fine-tuning

### 3. Enhanced Training
- Comprehensive metrics logging
- Early stopping with patience
- Model checkpointing
- WandB artifact saving

### 4. Flexible Configuration
- YAML-based configuration
- Command-line overrides
- Default fallbacks

## 🛠️ Advanced Usage

### Custom Model Paths

```bash
python semviqa_pipeline.py \
    --model_tc "path/to/your/model" \
    --model_bc "path/to/binary/model" \
    --model_evidence_QA "path/to/qa/model"
```

### Training Only

```bash
python semviqa_training_with_wandb.py \
    --train_data ./data/train.csv \
    --dev_data ./data/val.csv \
    --wandb_project "my-training" \
    --epochs 20
```

### Configuration Override

```python
from config_loader import load_config

config = load_config("my_config.yaml")
config["training"]["epochs"] = 20
config["training"]["learning_rate"] = 5e-5
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `batch_size` in config
   - Reduce `max_length`
   - Use gradient accumulation

2. **Model Download Issues**
   - Check internet connection
   - Verify HuggingFace access
   - Try different model names

3. **WandB Issues**
   - Run `wandb login`
   - Check project permissions
   - Verify entity settings

4. **Import Errors**
   - Ensure SemViQA directory exists
   - Check Python path
   - Install all requirements

## 📚 Example Output

```
🚀 Starting SemViQA Pipeline...
==================================================
📋 Configuration:
  output_dir: ./semviqa_output
  model_evidence_QA: SemViQA/qatc-infoxlm-viwikifc
  model_bc: SemViQA/bc-infoxlm-viwikifc
  model_tc: SemViQA/tc-infoxlm-viwikifc
==================================================

Downloading data from Kaggle...
✅ Configuration loaded from pipeline_config.yaml
Initialized SemViQA pipeline on device: cuda

Making inference and fixing labels...
Processing: 100%|██████████| 1000/1000 [02:15<00:00,  7.38it/s]

Label distribution after fixing:
no          450
intrinsic   300
extrinsic   250

Starting fine-tuning...
✅ Configuration loaded from pipeline_config.yaml
Saved training data: 4000 samples
Saved validation data: 1000 samples

Running training command: python semviqa_training_with_wandb.py ...
Fine-tuning completed successfully!

Making predictions on private test data...
Predicting: 100%|██████████| 500/500 [01:30<00:00,  5.52it/s]

✅ Pipeline completed successfully!
==================================================
📊 Results Summary:
  Fixed test data samples: 1000
  Training data samples: 5000
  Private test predictions: 500
  Model saved to: ./semviqa_output/finetuned_model

📈 Label Distribution (Fixed Test Data):
no          450
intrinsic   300
extrinsic   250

🎯 Final Predictions Distribution:
no          380
intrinsic   420
extrinsic   200
```

## 🎉 Success!

The pipeline is now ready to use! It provides a complete end-to-end solution for Vietnamese fact-checking with:

- ✅ Label mapping from SemViQA to custom format
- ✅ Inference pipeline with data download
- ✅ Three-class classification fine-tuning
- ✅ WandB logging and artifact saving
- ✅ Private test data prediction
- ✅ Comprehensive documentation and testing

You can now run the pipeline and get predictions on your private test data with the custom label scheme!
