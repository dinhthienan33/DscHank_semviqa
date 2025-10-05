# SemViQA Pipeline for Vietnamese Fact-Checking

This pipeline implements a complete workflow for Vietnamese fact-checking using the SemViQA framework with custom label mapping and wandb integration.

## Features

1. **Label Mapping**: Converts SemViQA labels to custom format:
   - `SUPPORTED` → `no`
   - `REFUTED` → `intrinsic`
   - `NEI` → `extrinsic`

2. **Inference Pipeline**: Downloads test data and makes predictions using pre-trained SemViQA models

3. **Fine-tuning**: Fine-tunes the model using three-class classification with the fixed labels

4. **WandB Integration**: Comprehensive logging and model artifact saving

5. **Private Test Prediction**: Makes predictions on private test data after fine-tuning

## Installation

1. Install dependencies:
```bash
pip install -r semviqa_pipeline_requirements.txt
```

2. Make sure you have the SemViQA directory in your project root

3. Set up WandB (optional but recommended):
```bash
wandb login
```

## Usage

### Quick Start

Run the complete pipeline with default settings:

```bash
python run_semviqa_pipeline.py
```

### Advanced Usage

Run with custom parameters:

```bash
python semviqa_pipeline.py \
    --output_dir ./my_output \
    --learning_rate 5e-5 \
    --epochs 15 \
    --batch_size 16 \
    --model_tc "SemViQA/tc-xlmr-viwikifc"
```

### Training Only

If you want to run only the training with wandb logging:

```bash
python semviqa_training_with_wandb.py \
    --train_data ./data/train.csv \
    --dev_data ./data/val.csv \
    --output_dir ./output \
    --wandb_project "my-semviqa-project" \
    --epochs 20 \
    --batch_size 8
```

## Pipeline Steps

1. **Data Download**: Downloads public and private test data from Kaggle
2. **Label Inference**: Uses SemViQA to predict labels on public test data
3. **Label Mapping**: Converts SemViQA labels to custom format
4. **Training Data Preparation**: Combines original training data with fixed test data
5. **Model Fine-tuning**: Fine-tunes the three-class classification model
6. **WandB Logging**: Logs metrics, confusion matrices, and saves model artifacts
7. **Private Test Prediction**: Makes predictions on private test data using the fine-tuned model

## Output Files

The pipeline generates several output files:

- `fixed_test_data.csv`: Test data with fixed labels
- `training_data.csv`: Combined training data
- `private_test_predictions.csv`: Predictions on private test data
- `finetuned_model/`: Directory containing the fine-tuned model
- `training_summary.json`: Training summary statistics

## Configuration

Key parameters you can adjust:

- `learning_rate`: Learning rate for fine-tuning (default: 3e-5)
- `epochs`: Number of training epochs (default: 10)
- `batch_size`: Training batch size (default: 8)
- `max_length`: Maximum sequence length (default: 256)
- `patience`: Early stopping patience (default: 5)
- `thres_evidence`: Evidence threshold for SemViQA (default: 0.5)
- `length_ratio_threshold`: Length ratio threshold for evidence extraction (default: 0.6)

## WandB Integration

The pipeline automatically logs:

- Training and validation metrics
- Confusion matrices
- Model artifacts
- Training configuration
- Best model checkpoints

To use WandB:

1. Create a WandB account at https://wandb.ai
2. Run `wandb login` to authenticate
3. The pipeline will automatically create runs and log metrics

## Model Requirements

The pipeline expects the following SemViQA models to be available on HuggingFace:

- `SemViQA/qatc-infoxlm-viwikifc`: Question Answering Token Classifier
- `SemViQA/bc-infoxlm-viwikifc`: Binary Classification model
- `SemViQA/tc-infoxlm-viwikifc`: Three-class Classification model

## Data Format

### Input Data
The pipeline expects CSV files with the following columns:
- `claim`: The claim to verify
- `context`: The context/evidence
- `verdict`: The ground truth label (for training data)

### Output Data
The pipeline outputs CSV files with:
- `predicted_label`: The predicted label (no/intrinsic/extrinsic)
- `confidence`: Prediction confidence
- `original_verdict`: Original SemViQA verdict (for fixed test data)

## Troubleshooting

1. **CUDA Out of Memory**: Reduce `batch_size` or `max_length`
2. **Model Download Issues**: Ensure you have internet connection and HuggingFace access
3. **WandB Issues**: Check your WandB authentication with `wandb login`
4. **SemViQA Import Errors**: Ensure the SemViQA directory is in your project root

## Example Output

```
🚀 Starting SemViQA Pipeline...
==================================================
📋 Configuration:
  output_dir: ./semviqa_output
  model_evidence_QA: SemViQA/qatc-infoxlm-viwikifc
  model_bc: SemViQA/bc-infoxlm-viwikifc
  model_tc: SemViQA/tc-infoxlm-viwikifc
==================================================

✅ Pipeline completed successfully!
==================================================
📊 Results Summary:
  Fixed test data samples: 1000
  Training data samples: 5000
  Private test predictions: 500
  Model saved to: ./semviqa_output/finetuned_model

📈 Label Distribution (Fixed Test Data):
intrinsic    450
no          300
extrinsic   250

🎯 Final Predictions Distribution:
intrinsic    380
no          420
extrinsic   200
```
