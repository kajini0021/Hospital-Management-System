"""
FT-Transformer Implementation 
Feature Tokenizer + Transformer
For Vital Sign Forecasting (Time-series prediction)

FT-Transformer treats each feature as a token and applies standard
transformer architecture for regression tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json
import os


def convert_to_python_types(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_python_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj
from typing import Dict, Tuple, List
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from tabular_preprocessing import prepare_vital_forecasting_data


class TabularRegressionDataset(Dataset):
    """PyTorch dataset for tabular regression"""
    
    def __init__(self, X_cat, X_cont, y):
        self.X_cat = torch.LongTensor(X_cat)
        self.X_cont = torch.FloatTensor(X_cont)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X_cat[idx], self.X_cont[idx], self.y[idx]


class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer for tabular regression
    
    Architecture:
    1. Feature Tokenization: Each feature becomes a token with learnable embedding
    2. Positional Encoding: Add position information
    3. Transformer Encoder: Standard multi-head self-attention layers
    4. Prediction Head: Regression output
    """
    
    def __init__(self, categories, num_continuous, d_token=64, n_blocks=3,
                 attention_n_heads=8, attention_dropout=0.2, ffn_d_hidden=128,
                 ffn_dropout=0.1, residual_dropout=0.0, num_outputs=1):
        """
        Args:
            categories: List of cardinalities for categorical features
            num_continuous: Number of continuous features
            d_token: Token embedding dimension
            n_blocks: Number of transformer blocks
            attention_n_heads: Number of attention heads
            attention_dropout: Dropout for attention
            ffn_d_hidden: Hidden dimension in feed-forward network
            ffn_dropout: Dropout for FFN
            residual_dropout: Dropout for residual connections
            num_outputs: Number of regression outputs
        """
        super().__init__()
        
        self.num_categories = len(categories)
        self.num_continuous = num_continuous
        self.d_token = d_token
        
        # Feature tokenization
        # Categorical embeddings
        self.cat_tokenizers = nn.ModuleList([
            nn.Embedding(num_classes, d_token) for num_classes in categories
        ])
        
        # Continuous feature tokenization (linear projection)
        self.cont_tokenizers = nn.ModuleList([
            nn.Linear(1, d_token) for _ in range(num_continuous)
        ])
        
        # CLS token (for aggregation)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        
        # Positional embeddings
        total_tokens = 1 + self.num_categories + num_continuous  # CLS + features
        self.positional_embedding = nn.Parameter(torch.randn(1, total_tokens, d_token))
        
        # Transformer encoder blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=attention_n_heads,
            dim_feedforward=ffn_d_hidden,
            dropout=ffn_dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_blocks)
        
        # Regression head
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.ReLU(),
            nn.Dropout(residual_dropout),
            nn.Linear(d_token, num_outputs)
        )
    
    def forward(self, x_cat, x_cont):
        """
        Args:
            x_cat: [batch_size, num_categories]
            x_cont: [batch_size, num_continuous]
        
        Returns:
            predictions: [batch_size, num_outputs]
        """
        batch_size = x_cat.size(0)
        
        # Tokenize categorical features
        cat_tokens = [tokenizer(x_cat[:, i]) for i, tokenizer in enumerate(self.cat_tokenizers)]
        cat_tokens = torch.stack(cat_tokens, dim=1)  # [batch, num_cat, d_token]
        
        # Tokenize continuous features
        cont_tokens = [tokenizer(x_cont[:, i:i+1]) for i, tokenizer in enumerate(self.cont_tokenizers)]
        cont_tokens = torch.stack(cont_tokens, dim=1)  # [batch, num_cont, d_token]
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # [batch, 1, d_token]
        
        # Concatenate all tokens
        tokens = torch.cat([cls_tokens, cat_tokens, cont_tokens], dim=1)  # [batch, total_tokens, d_token]
        
        # Add positional embeddings
        tokens = tokens + self.positional_embedding
        
        # Apply transformer
        tokens = self.transformer(tokens)
        
        # Use CLS token for prediction
        cls_output = tokens[:, 0, :]  # [batch, d_token]
        
        # Regression head
        predictions = self.head(cls_output)  # [batch, num_outputs]
        
        return predictions


class FTTransformerTrainer:
    """Trainer for FT-Transformer"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'val_rmse': [], 'val_mae': []}
    
    def train_epoch(self, train_loader, criterion, optimizer):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for x_cat, x_cont, y in train_loader:
            x_cat = x_cat.to(self.device)
            x_cont = x_cont.to(self.device)
            y = y.to(self.device)
            
            optimizer.zero_grad()
            predictions = self.model(x_cat, x_cont)
            loss = criterion(predictions, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, data_loader, criterion):
        """Evaluate model"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for x_cat, x_cont, y in data_loader:
                x_cat = x_cat.to(self.device)
                x_cont = x_cont.to(self.device)
                y = y.to(self.device)
                
                predictions = self.model(x_cat, x_cont)
                loss = criterion(predictions, y)
                
                total_loss += loss.item()
                all_preds.append(predictions.cpu().numpy())
                all_labels.append(y.cpu().numpy())
        
        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        
        avg_loss = total_loss / len(data_loader)
        rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
        mae = mean_absolute_error(all_labels, all_preds)
        
        return avg_loss, rmse, mae, all_preds, all_labels
    
    def fit(self, train_loader, val_loader, epochs=50, lr=1e-3, patience=10):
        """Train model with early stopping"""
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        print("Training FT-Transformer model...")
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_rmse, val_mae, _, _ = self.evaluate(val_loader, criterion)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_rmse)
            self.history['val_mae'].append(val_mae)
            
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val RMSE: {val_rmse:.4f}, "
                  f"Val MAE: {val_mae:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint('fttransformer_outputs/best_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.load_checkpoint('fttransformer_outputs/best_model.pt')
        print(f"✓ Training completed. Best Val Loss: {best_val_loss:.4f}")
        
        return self.history
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))


def plot_training_curves(history, save_path=None):
    """Plot training history"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # RMSE
    axes[1].plot(history['val_rmse'], label='Val RMSE', linewidth=2, color='green')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('RMSE', fontsize=12)
    axes[1].set_title('Validation RMSE', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # MAE
    axes[2].plot(history['val_mae'], label='Val MAE', linewidth=2, color='orange')
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('MAE', fontsize=12)
    axes[2].set_title('Validation MAE', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training curves saved to {save_path}")
    
    plt.show()


def plot_predictions(y_true, y_pred, target_names, save_path=None):
    """Plot true vs predicted for each target"""
    num_targets = y_true.shape[1]
    fig, axes = plt.subplots(1, num_targets, figsize=(7*num_targets, 6))
    
    if num_targets == 1:
        axes = [axes]
    
    for i, (ax, target_name) in enumerate(zip(axes, target_names)):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.5, s=20)
        ax.plot([y_true[:, i].min(), y_true[:, i].max()], 
               [y_true[:, i].min(), y_true[:, i].max()], 
               'r--', linewidth=2, label='Perfect Prediction')
        
        # Calculate R²
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        
        ax.set_xlabel(f'True {target_name}', fontsize=12)
        ax.set_ylabel(f'Predicted {target_name}', fontsize=12)
        ax.set_title(f'{target_name} Prediction (R² = {r2:.3f})', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Prediction plots saved to {save_path}")
    
    plt.show()


def plot_residuals(y_true, y_pred, target_names, save_path=None):
    """Plot residual distribution"""
    num_targets = y_true.shape[1]
    fig, axes = plt.subplots(1, num_targets, figsize=(7*num_targets, 6))
    
    if num_targets == 1:
        axes = [axes]
    
    for i, (ax, target_name) in enumerate(zip(axes, target_names)):
        residuals = y_true[:, i] - y_pred[:, i]
        
        ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('Residual', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'{target_name} Residual Distribution', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # Add statistics
        mean_res = np.mean(residuals)
        std_res = np.std(residuals)
        ax.text(0.05, 0.95, f'Mean: {mean_res:.2f}\nStd: {std_res:.2f}',
               transform=ax.transAxes, fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Residual plots saved to {save_path}")
    
    plt.show()


def main():
    """Main training pipeline for FT-Transformer"""
    print("="*60)
    print("FT-Transformer Training Pipeline - Vital Sign Forecasting")
    print("="*60)
    
    # Prepare data
    print("\n1. Loading and preparing data...")
    data = prepare_vital_forecasting_data()
    (X_cat_train, X_cont_train, y_train,
     X_cat_val, X_cont_val, y_val,
     X_cat_test, X_cont_test, y_test,
     preprocessor) = data
    
    target_names = ['BP Systolic (6h ahead)', 'Heart Rate (6h ahead)']
    
    print(f"✓ Data loaded")
    print(f"  Training samples: {len(y_train)}")
    print(f"  Validation samples: {len(y_val)}")
    print(f"  Test samples: {len(y_test)}")
    print(f"  Categorical features: {X_cat_train.shape[1]}")
    print(f"  Continuous features: {X_cont_train.shape[1]}")
    print(f"  Target variables: {y_train.shape[1]} ({', '.join(target_names)})")
    
    # Create dataloaders
    print("\n2. Creating data loaders...")
    train_dataset = TabularRegressionDataset(X_cat_train, X_cont_train, y_train)
    val_dataset = TabularRegressionDataset(X_cat_val, X_cont_val, y_val)
    test_dataset = TabularRegressionDataset(X_cat_test, X_cont_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    # Initialize model
    print("\n3. Initializing FT-Transformer model...")
    categories = preprocessor.get_categorical_dims()
    num_continuous = X_cont_train.shape[1]
    num_outputs = y_train.shape[1]
    
    model = FTTransformer(
        categories=categories,
        num_continuous=num_continuous,
        d_token=64,
        n_blocks=3,
        attention_n_heads=8,
        attention_dropout=0.2,
        ffn_d_hidden=128,
        ffn_dropout=0.1,
        residual_dropout=0.0,
        num_outputs=num_outputs
    )
    
    print(f"✓ Model initialized")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\n4. Training model...")
    trainer = FTTransformerTrainer(model)
    history = trainer.fit(train_loader, val_loader, epochs=50, lr=1e-3, patience=10)
    
    # Evaluate on test set
    print("\n5. Evaluating on test set...")
    criterion = nn.MSELoss()
    test_loss, test_rmse, test_mae, test_preds, test_labels = trainer.evaluate(test_loader, criterion)
    
    # Calculate per-target metrics
    metrics = {'overall': {'mse': float(test_loss), 'rmse': float(test_rmse), 'mae': float(test_mae)}}
    
    for i, target_name in enumerate(target_names):
        target_rmse = np.sqrt(mean_squared_error(test_labels[:, i], test_preds[:, i]))
        target_mae = mean_absolute_error(test_labels[:, i], test_preds[:, i])
        target_r2 = r2_score(test_labels[:, i], test_preds[:, i])
        
        metrics[target_name] = {
            'rmse': float(target_rmse),
            'mae': float(target_mae),
            'r2': float(target_r2)
        }
    
    print("\n" + "="*60)
    print("Test Set Performance:")
    print("="*60)
    print(f"Overall RMSE: {test_rmse:.4f}")
    print(f"Overall MAE: {test_mae:.4f}")
    print("\nPer-Target Metrics:")
    for target_name in target_names:
        print(f"\n{target_name}:")
        for metric, value in metrics[target_name].items():
            print(f"  {metric.upper()}: {value:.4f}")
    
    # Save results
    print("\n6. Saving results...")
    os.makedirs('fttransformer_outputs', exist_ok=True)
    
    # Save metrics
    with open('fttransformer_outputs/fttransformer_metrics.json', 'w') as f:
        json.dump(convert_to_python_types(metrics), f, indent=2)
    
    # Save predictions
    results_df = pd.DataFrame({
        'true_bp_systolic': test_labels[:, 0],
        'pred_bp_systolic': test_preds[:, 0],
        'true_heart_rate': test_labels[:, 1],
        'pred_heart_rate': test_preds[:, 1],
        'error_bp_systolic': test_labels[:, 0] - test_preds[:, 0],
        'error_heart_rate': test_labels[:, 1] - test_preds[:, 1]
    })
    results_df.to_csv('fttransformer_outputs/fttransformer_predictions.csv', index=False)
    
    # Plot results
    print("\n7. Generating visualizations...")
    plot_training_curves(history, save_path='fttransformer_outputs/fttransformer_training_curves.png')
    plot_predictions(test_labels, test_preds, target_names,
                    save_path='fttransformer_outputs/fttransformer_predictions_plot.png')
    plot_residuals(test_labels, test_preds, target_names,
                  save_path='fttransformer_outputs/fttransformer_residuals.png')
    
    print("\n" + "="*60)
    print("✓ FT-Transformer Training Pipeline Completed Successfully!")
    print("="*60)
    print(f"\nResults saved in: fttransformer_outputs/")
    print(f"  - Metrics: fttransformer_metrics.json")
    print(f"  - Predictions: fttransformer_predictions.csv")
    print(f"  - Model: best_model.pt")


if __name__ == '__main__':
    main()
