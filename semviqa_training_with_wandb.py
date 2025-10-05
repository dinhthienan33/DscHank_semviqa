#!/usr/bin/env python3
"""
Enhanced SemViQA Training Script with WandB Integration
This script provides enhanced training capabilities with comprehensive wandb logging
"""

import torch
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, XLMRobertaTokenizerFast
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, classification_report, precision_score, recall_score, cohen_kappa_score, matthews_corrcoef, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm
import os
import time
import multiprocessing
import wandb
import argparse
from datetime import datetime

# Add SemViQA to path
import sys
sys.path.append('SemViQA')

from semviqa.tvc.data_utils import Data
from semviqa.tvc.model import ClaimModelConfig, ClaimModelForClassification

multiprocessing.set_start_method('spawn', force=True)

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def count_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'The model has {trainable_params:,} trainable parameters')
    print(f'The model has {total_params:,} total parameters')
    return trainable_params, total_params

def compute_metrics(y_true, y_pred, y_prob=None):
    """Compute comprehensive metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'cohen_kappa': cohen_kappa_score(y_true, y_pred),
        'matthews_corrcoef': matthews_corrcoef(y_true, y_pred)
    }
    
    # Add per-class metrics
    for i in range(len(np.unique(y_true))):
        metrics[f'f1_class_{i}'] = f1_score(y_true, y_pred, labels=[i], average='macro', zero_division=0)
        metrics[f'precision_class_{i}'] = precision_score(y_true, y_pred, labels=[i], average='macro', zero_division=0)
        metrics[f'recall_class_{i}'] = recall_score(y_true, y_pred, labels=[i], average='macro', zero_division=0)
    
    return metrics

def log_confusion_matrix(y_true, y_pred, class_names=None):
    """Log confusion matrix to wandb"""
    cm = confusion_matrix(y_true, y_pred)
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(cm))]
    
    # Create confusion matrix table
    cm_data = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            cm_data.append([class_names[i], class_names[j], int(cm[i, j])])
    
    wandb.log({"confusion_matrix": wandb.Table(
        columns=["Actual", "Predicted", "Count"],
        data=cm_data
    )})

def main_with_wandb(args):
    """Main training function with wandb integration"""
    
    # Initialize wandb
    wandb.init(
        project=args.wandb_project,
        config={
            "learning_rate": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "model_name": args.model_name,
            "num_classes": args.n_classes,
            "dropout": args.dropout_prob,
            "loss_type": args.type_loss,
            "patience": args.patience,
            "accumulation_steps": args.accumulation_steps,
            "is_pretrained": args.is_pretrained,
            "train_data": args.train_data,
            "dev_data": args.dev_data,
            "output_dir": args.output_dir
        },
        name=f"semviqa-training-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wandb.config.update({"device": str(device)})

    # Load data
    train_data = pd.read_csv(args.train_data).reset_index()
    dev_data = pd.read_csv(args.dev_data).reset_index()

    train_data["id"] = train_data.index
    dev_data["id"] = dev_data.index

    if args.n_classes == 2:
        train_data = train_data[train_data["verdict"] != "NEI"]
        dev_data = dev_data[dev_data["verdict"] != "NEI"]

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Log data info
    wandb.log({
        "train_samples": len(train_data),
        "dev_samples": len(dev_data),
        "train_label_distribution": dict(train_data["verdict"].value_counts()),
        "dev_label_distribution": dict(dev_data["verdict"].value_counts())
    })

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Initialize model
    if args.is_pretrained:
        config = ClaimModelConfig.from_pretrained(args.model_name)
        config.num_labels = args.n_classes
        config.dropout = args.dropout_prob
        config.loss_type = args.type_loss
        model = ClaimModelForClassification.from_pretrained(args.model_name, config=config).to(device)
    else:
        config = ClaimModelConfig(
            model_name=args.model_name,
            num_labels=args.n_classes,
            dropout=args.dropout_prob,
            loss_type=args.type_loss
        )
        model = ClaimModelForClassification(config).to(device)
    
    trainable_params, total_params = count_parameters(model)
    wandb.config.update({
        "trainable_parameters": trainable_params,
        "total_parameters": total_params
    })

    # Prepare datasets
    train_dataset = Data(train_data, tokenizer, args, max_len=args.max_len)
    dev_dataset = Data(dev_data, tokenizer, args, max_len=args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Initialize optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr)

    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=0, 
        num_training_steps=len(train_loader) * args.epochs
    )

    # Training loop
    best_f1 = 0
    patience_counter = 0
    training_start_time = time.time()

    for epoch in range(args.epochs):
        set_seed(42)
        epoch_start_time = time.time()
        
        print(f'Epoch {epoch+1}/{args.epochs}')
        print('-'*30)

        # Training phase
        model.train()
        train_losses = []
        true_labels = []
        predicted_labels = []
        all_probabilities = []

        for batch_idx, data in enumerate(tqdm(train_loader, desc="Training")):
            y_true = data['targets'].to(device)
            input_ids = data['input_ids'].to(device)
            attention_mask = data['attention_masks'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=y_true)
            loss = outputs["loss"]
            logits = outputs["logits"]
            
            train_losses.append(loss.item())

            loss.backward()
            
            if (batch_idx + 1) % args.accumulation_steps == 0:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Get predictions
            probabilities = F.softmax(logits, dim=1)
            _, pred = torch.max(logits, dim=1)
            
            true_labels.extend(y_true.cpu().numpy())
            predicted_labels.extend(pred.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

        # Compute training metrics
        train_metrics = compute_metrics(true_labels, predicted_labels)
        train_metrics['loss'] = np.mean(train_losses)
        train_metrics['learning_rate'] = lr_scheduler.get_last_lr()[0]
        
        epoch_training_time = time.time() - epoch_start_time
        train_metrics['epoch_training_time'] = epoch_training_time

        # Validation phase
        model.eval()
        eval_losses = []
        y_true_list = []
        y_pred_list = []
        y_prob_list = []

        eval_start_time = time.time()
        with torch.no_grad():
            for data in tqdm(dev_loader, desc="Validation"):
                y_true = data['targets'].to(device)
                input_ids = data['input_ids'].to(device)
                attention_mask = data['attention_masks'].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=y_true)
                loss = outputs["loss"]
                logits = outputs["logits"]
                
                eval_losses.append(loss.item())

                probabilities = F.softmax(logits, dim=1)
                _, pred = torch.max(logits, dim=1)
                
                y_true_list.extend(y_true.cpu().numpy())
                y_pred_list.extend(pred.cpu().numpy())
                y_prob_list.extend(probabilities.cpu().numpy())

        # Compute validation metrics
        val_metrics = compute_metrics(y_true_list, y_pred_list)
        val_metrics['loss'] = np.mean(eval_losses)
        
        epoch_eval_time = time.time() - eval_start_time
        val_metrics['epoch_eval_time'] = epoch_eval_time

        # Log metrics to wandb
        log_dict = {}
        for key, value in train_metrics.items():
            log_dict[f'train/{key}'] = value
        for key, value in val_metrics.items():
            log_dict[f'val/{key}'] = value
        
        log_dict['epoch'] = epoch + 1
        log_dict['total_time'] = time.time() - training_start_time
        
        wandb.log(log_dict)

        # Print epoch results
        print(f'Training - Loss: {train_metrics["loss"]:.4f}, F1: {train_metrics["f1_macro"]:.4f}, Acc: {train_metrics["accuracy"]:.4f}')
        print(f'Validation - Loss: {val_metrics["loss"]:.4f}, F1: {val_metrics["f1_macro"]:.4f}, Acc: {val_metrics["accuracy"]:.4f}')

        # Save best model
        if val_metrics['f1_macro'] > best_f1:
            patience_counter = 0
            best_f1 = val_metrics['f1_macro']
            
            # Save model
            tokenizer.save_pretrained(output_dir)
            model.save_pretrained(output_dir)
            config.save_pretrained(output_dir)
            
            # Save model as wandb artifact
            artifact = wandb.Artifact(
                name=f"semviqa-best-model-epoch-{epoch+1}",
                type="model",
                description=f"Best model at epoch {epoch+1} with F1 score {best_f1:.4f}"
            )
            artifact.add_dir(output_dir)
            wandb.log_artifact(artifact)
            
            # Log confusion matrix for best model
            class_names = ['no', 'intrinsic', 'extrinsic'] if args.n_classes == 3 else ['intrinsic', 'extrinsic']
            log_confusion_matrix(y_true_list, y_pred_list, class_names)
            
            print(f'Saved best model at epoch {epoch+1} with F1: {best_f1:.4f}')
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.patience:
            print(f'Early stopping at epoch {epoch+1}')
            wandb.log({"early_stopped": True, "early_stop_epoch": epoch + 1})
            break

        torch.cuda.empty_cache()

    # Log final results
    total_training_time = time.time() - training_start_time
    wandb.log({
        "final/best_f1": best_f1,
        "final/total_training_time": total_training_time,
        "final/total_epochs": epoch + 1
    })

    # Save final training info
    training_info = {
        "best_f1": best_f1,
        "total_epochs": epoch + 1,
        "total_training_time": total_training_time,
        "early_stopped": patience_counter >= args.patience,
        "final_epoch": epoch + 1
    }
    
    with open(os.path.join(output_dir, 'training_summary.json'), 'w') as f:
        import json
        json.dump(training_info, f, indent=2)

    print(f'Training completed! Best F1: {best_f1:.4f}')
    wandb.finish()
    
    return output_dir

def parse_args():
    parser = argparse.ArgumentParser(description="SemViQA Training with WandB Integration")
    
    # Data arguments
    parser.add_argument('--train_data', type=str, default='data/train.csv', help='Training data path')
    parser.add_argument('--dev_data', type=str, default='data/dev.csv', help='Development data path')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='SemViQA/tc-infoxlm-viwikifc', help='Model name or path')
    parser.add_argument('--n_classes', type=int, default=3, help='Number of classes')
    parser.add_argument('--is_pretrained', type=int, default=1, help='Use pretrained model')
    
    # Training arguments
    parser.add_argument('--lr', type=float, default=3e-5, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--max_len', type=int, default=256, help='Maximum sequence length')
    parser.add_argument('--dropout_prob', type=float, default=0.3, help='Dropout probability')
    parser.add_argument('--accumulation_steps', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    
    # Loss and optimization
    parser.add_argument('--type_loss', type=str, default='ce', choices=['ce', 'focal', 'asymmetric'], help='Loss type')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of data loader workers')
    
    # WandB arguments
    parser.add_argument('--wandb_project', type=str, default='semviqa-pipeline', help='WandB project name')
    parser.add_argument('--wandb_entity', type=str, default=None, help='WandB entity')
    
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # Set wandb entity if provided
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity
    
    main_with_wandb(args)
