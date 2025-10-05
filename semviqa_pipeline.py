#!/usr/bin/env python3
"""
SemViQA Pipeline for Vietnamese Fact-Checking
This pipeline:
1. Downloads and processes test data
2. Makes inference using SemViQA and fixes labels (Supported/Refuted/NEI -> no/intrinsic/extrinsic)
3. Fine-tunes the model using three-class classification
4. Implements wandb logging and model artifact saving
5. Makes predictions on private test data after fine-tuning
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
import kagglehub
import wandb
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
from transformers import AutoTokenizer
import json
import argparse
from datetime import datetime

# Add SemViQA to path
sys.path.append('SemViQA')

from semviqa.pipeline import SemViQAPipeline
from semviqa.tvc.model import ClaimModelConfig, ClaimModelForClassification
from semviqa.tvc.main import main as train_main
from semviqa.tvc.data_utils import Data

# Import configuration loader
try:
    from config_loader import load_config, print_config
except ImportError:
    print("Warning: config_loader not found. Using default configuration.")
    def load_config(path=None):
        return {}
    def print_config(config):
        print("Using default configuration")


class SemViQAPipelineCustom:
    def __init__(self, model_evidence_QA="SemViQA/qatc-infoxlm-viwikifc", 
                 model_bc="SemViQA/bc-infoxlm-viwikifc", 
                 model_tc="SemViQA/tc-infoxlm-viwikifc",
                 thres_evidence=0.5, 
                 length_ratio_threshold=0.6, 
                 is_qatc_faster=False):
        """
        Initialize SemViQA pipeline with custom label mapping
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize SemViQA pipeline
        self.semviqa = SemViQAPipeline(
            model_evidence_QA=model_evidence_QA,
            model_bc=model_bc,
            model_tc=model_tc,
            thres_evidence=thres_evidence,
            length_ratio_threshold=length_ratio_threshold,
            is_qatc_faster=is_qatc_faster
        )
        
        # Label mapping from SemViQA to custom labels
        self.label_mapping = {
            'SUPPORTED': 'no',
            'REFUTED': 'intrinsic', 
            'NEI': 'extrinsic'
        }
        
        # Reverse mapping for training
        self.reverse_label_mapping = {
            'no': 0,
            'intrinsic': 1,
            'extrinsic': 2
        }
        
        print(f"Initialized SemViQA pipeline on device: {self.device}")
        print(f"Label mapping: {self.label_mapping}")

    def download_data(self):
        """Download data from Kaggle"""
        print("Downloading data from Kaggle...")
        
        # Download public test data
        public_path = kagglehub.dataset_download("anthiendinh/dsc-2025-public-test")
        public_train_path = os.path.join(public_path, "vihallu-train.csv")
        public_test_path = os.path.join(public_path, "vihallu-public-test.csv")
        
        # Download private test data
        private_path = kagglehub.dataset_download("anthiendinh/private-en")
        private_test_path = os.path.join(private_path, "vihallu-private-test.csv")
        
        print(f"Public data downloaded to: {public_path}")
        print(f"Private data downloaded to: {private_path}")
        
        return {
            'public_train': public_train_path,
            'public_test': public_test_path,
            'private_test': private_test_path
        }

    def load_and_process_data(self, data_paths):
        """Load and process the downloaded data and normalize column names"""
        print("Loading and processing data...")
        
        def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
            # If legacy columns exist, map them
            if 'response' not in df.columns and 'claim' in df.columns:
                df['response'] = df['claim']
            # Prefer explicit context; map legacy 'evidence' to 'context' if needed
            if 'context' not in df.columns and 'evidence' in df.columns:
                df['context'] = df['evidence']
            return df
        
        # Load public training data
        public_train = pd.read_csv(data_paths['public_train'])
        public_train = normalize_columns(public_train)
        print(f"Loaded public training data: {len(public_train)} samples")
        
        # Load public test data
        public_test = pd.read_csv(data_paths['public_test'])
        public_test = normalize_columns(public_test)
        print(f"Loaded public test data: {len(public_test)} samples")
        
        # Load private test data
        private_test = pd.read_csv(data_paths['private_test'])
        private_test = normalize_columns(private_test)
        print(f"Loaded private test data: {len(private_test)} samples")
        
        return {
            'public_train': public_train,
            'public_test': public_test,
            'private_test': private_test
        }

    def make_inference_and_fix_labels(self, test_data):
        """Make inference using SemViQA and fix labels"""
        print("Making inference and fixing labels...")
        
        results = []
        
        for idx, row in tqdm(test_data.iterrows(), total=len(test_data), desc="Processing"):
            response = row['response']
            context = row['context']
            
            # Make prediction using SemViQA
            result = self.semviqa.predict(response, context)
            
            # Map the verdict to our custom labels
            original_verdict = result['label']
            fixed_label = self.label_mapping.get(original_verdict, 'extrinsic')
            
            results.append({
                'id': idx,
                'response': response,
                'context': context,
                'original_verdict': original_verdict,
                'fixed_label': fixed_label,
                'label_id': self.reverse_label_mapping[fixed_label]
            })
        
        results_df = pd.DataFrame(results)
        
        # Print label distribution
        print("\nLabel distribution after fixing:")
        print(results_df['fixed_label'].value_counts())
        
        return results_df

    def prepare_training_data(self, original_train_data, fixed_test_data):
        """Prepare training data by combining original and fixed data"""
        print("Preparing training data...")
        
        # Convert original training data to our format
        original_formatted = []
        for idx, row in original_train_data.iterrows():
            # Map original labels to our format
            original_verdict = row['label']
            fixed_label = self.label_mapping.get(original_verdict, 'extrinsic')
            
            original_formatted.append({
                'response': row['response'],
                'context': row['context'],
                'label': fixed_label,
                'label_id': self.reverse_label_mapping[fixed_label]
            })
        
        # Combine original and fixed data
        combined_data = pd.DataFrame(original_formatted)
        
        # Add fixed test data as additional training data
        additional_data = fixed_test_data[['response', 'context', 'fixed_label', 'label_id']].copy()
        additional_data = additional_data.rename(columns={'fixed_label': 'label'})
        
        # Combine all data
        all_training_data = pd.concat([combined_data, additional_data], ignore_index=True)
        
        print(f"Combined training data: {len(all_training_data)} samples")
        print("Final label distribution:")
        print(all_training_data['label'].value_counts())
        
        return all_training_data

    def setup_wandb(self, project_name="semviqa-pipeline", config=None):
        """Setup wandb logging"""
        wandb_config = {
            "learning_rate": 3e-5,
            "epochs": 10,
            "batch_size": 8,
            "max_length": 256,
            "model_name": "SemViQA/tc-infoxlm-viwikifc",
            "num_classes": 3,
            "loss_type": "ce",
            "dropout": 0.3,
            "patience": 5
        }
        
        if config:
            wandb_config.update(config)
        
        wandb.init(
            project=project_name,
            config=wandb_config,
            name=f"semviqa-run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        
        return wandb_config

    def fine_tune_model(self, training_data, output_dir="./semviqa_finetuned", wandb_config=None):
        """Fine-tune the model using three-class classification"""
        print("Starting fine-tuning...")
        
        # Setup wandb
        if wandb_config is None:
            wandb_config = self.setup_wandb()
        
        # Split data for training and validation
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(training_data, test_size=0.2, random_state=42, stratify=training_data['label'])
        
        # Save data for training
        train_path = os.path.join(output_dir, "train.csv")
        val_path = os.path.join(output_dir, "val.csv")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Prepare data in the format expected by SemViQA training
        train_data_formatted = train_df[['response', 'context', 'label']].copy()
        val_data_formatted = val_df[['response', 'context', 'label']].copy()
        
        train_data_formatted.to_csv(train_path, index=False)
        val_data_formatted.to_csv(val_path, index=False)
        
        print(f"Saved training data: {len(train_data_formatted)} samples")
        print(f"Saved validation data: {len(val_data_formatted)} samples")
        
        # Import the training script
        import subprocess
        import sys
        
        # Use the enhanced training script with wandb
        cmd = [
            sys.executable, "semviqa_training_with_wandb.py",
            "--train_data", train_path,
            "--dev_data", val_path,
            "--model_name", wandb_config.get("model_name", "SemViQA/tc-infoxlm-viwikifc"),
            "--lr", str(wandb_config.get("learning_rate", 3e-5)),
            "--epochs", str(wandb_config.get("epochs", 10)),
            "--batch_size", str(wandb_config.get("batch_size", 8)),
            "--max_len", str(wandb_config.get("max_length", 256)),
            "--output_dir", output_dir,
            "--n_classes", str(wandb_config.get("num_classes", 3)),
            "--dropout_prob", str(wandb_config.get("dropout", 0.3)),
            "--patience", str(wandb_config.get("patience", 5)),
            "--type_loss", wandb_config.get("loss_type", "ce"),
            "--is_pretrained", "1",
            "--wandb_project", "semviqa-pipeline"
        ]
        
        # Start training with wandb logging
        try:
            print("Running training command:", " ".join(cmd))
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("Fine-tuning completed successfully!")
            
        except subprocess.CalledProcessError as e:
            print(f"Error during training: {e}")
            print(f"STDOUT: {e.stdout}")
            print(f"STDERR: {e.stderr}")
            wandb.finish(exit_code=1)
            raise
        
        return output_dir

    def load_finetuned_model(self, model_path):
        """Load the fine-tuned model"""
        print(f"Loading fine-tuned model from {model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        config = ClaimModelConfig.from_pretrained(model_path)
        model = ClaimModelForClassification.from_pretrained(model_path, config=config)
        
        return model, tokenizer

    def predict_on_private_test(self, model, tokenizer, private_test_data, output_path="./private_test_predictions.csv"):
        """Make predictions on private test data using fine-tuned model"""
        print("Making predictions on private test data...")
        
        model.to(self.device)
        model.eval()
        
        predictions = []
        
        for idx, row in tqdm(private_test_data.iterrows(), total=len(private_test_data), desc="Predicting"):
            response = row['response']
            context = row['context']
            
            # Tokenize
            encoding = tokenizer.encode_plus(
                response,
                context,
                truncation=True,
                add_special_tokens=True,
                max_length=256,
                padding='max_length',
                return_attention_mask=True,
                return_token_type_ids=False,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs["logits"]
                probabilities = torch.softmax(logits, dim=1)
                predicted_class = torch.argmax(logits, dim=1).cpu().numpy()[0]
                confidence = torch.max(probabilities, dim=1)[0].cpu().numpy()[0]
            
            # Map back to labels
            label_mapping = {0: 'no', 1: 'intrinsic', 2: 'extrinsic'}
            predicted_label = label_mapping[predicted_class]
            
            predictions.append({
                'id': idx,
                'response': response,
                'context': context,
                'predicted_label': predicted_label,
                'predicted_class': predicted_class,
                'confidence': confidence
            })
        
        predictions_df = pd.DataFrame(predictions)
        
        # Save predictions
        predictions_df.to_csv(output_path, index=False)
        print(f"Predictions saved to {output_path}")
        
        # Print distribution
        print("\nPrediction distribution:")
        print(predictions_df['predicted_label'].value_counts())
        
        return predictions_df

    def run_full_pipeline(self, output_base_dir="./semviqa_output"):
        """Run the complete pipeline"""
        print("Starting SemViQA Pipeline...")
        
        # Create output directory
        os.makedirs(output_base_dir, exist_ok=True)
        
        try:
            # Step 1: Download data
            data_paths = self.download_data()
            
            # Step 2: Load and process data
            datasets = self.load_and_process_data(data_paths)
            
            # Step 3: Make inference and fix labels on public test data
            fixed_test_data = self.make_inference_and_fix_labels(datasets['public_test'])
            fixed_test_path = os.path.join(output_base_dir, "fixed_test_data.csv")
            fixed_test_data.to_csv(fixed_test_path, index=False)
            print(f"Fixed test data saved to {fixed_test_path}")
            
            # Step 4: Prepare training data
            training_data = self.prepare_training_data(datasets['public_train'], fixed_test_data)
            training_data_path = os.path.join(output_base_dir, "training_data.csv")
            training_data.to_csv(training_data_path, index=False)
            print(f"Training data saved to {training_data_path}")
            
            # Step 5: Fine-tune model
            model_output_dir = os.path.join(output_base_dir, "finetuned_model")
            self.fine_tune_model(training_data, model_output_dir)
            
            # Step 6: Load fine-tuned model and make predictions on private test
            model, tokenizer = self.load_finetuned_model(model_output_dir)
            predictions = self.predict_on_private_test(
                model, tokenizer, datasets['private_test'],
                os.path.join(output_base_dir, "private_test_predictions.csv")
            )
            
            print("Pipeline completed successfully!")
            
            # Finish wandb run
            wandb.finish()
            
            return {
                'fixed_test_data': fixed_test_data,
                'training_data': training_data,
                'predictions': predictions,
                'model_path': model_output_dir
            }
            
        except Exception as e:
            print(f"Error in pipeline: {e}")
            wandb.finish(exit_code=1)
            raise


def main():
    parser = argparse.ArgumentParser(description="SemViQA Pipeline for Vietnamese Fact-Checking")
    parser.add_argument("--output_dir", type=str, default="./semviqa_output", help="Output directory")
    parser.add_argument("--model_evidence_QA", type=str, default="SemViQA/qatc-infoxlm-viwikifc", help="Evidence QA model")
    parser.add_argument("--model_bc", type=str, default="SemViQA/bc-infoxlm-viwikifc", help="Binary classification model")
    parser.add_argument("--model_tc", type=str, default="SemViQA/tc-infoxlm-viwikifc", help="Three-class classification model")
    parser.add_argument("--thres_evidence", type=float, default=0.5, help="Evidence threshold")
    parser.add_argument("--length_ratio_threshold", type=float, default=0.6, help="Length ratio threshold")
    parser.add_argument("--learning_rate", type=float, default=3e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = SemViQAPipelineCustom(
        model_evidence_QA=args.model_evidence_QA,
        model_bc=args.model_bc,
        model_tc=args.model_tc,
        thres_evidence=args.thres_evidence,
        length_ratio_threshold=args.length_ratio_threshold
    )
    
    # Run pipeline
    results = pipeline.run_full_pipeline(args.output_dir)
    
    print("Pipeline execution completed!")


if __name__ == "__main__":
    main()
