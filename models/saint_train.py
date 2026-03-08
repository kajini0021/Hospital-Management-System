"""
SAINT Model Implementation
Self-Attention and Intersample Attention Transformer
For Readmission Risk Prediction

SAINT combines:
- Self-attention across features (column-wise)
- Intersample attention across samples in a batch (row-wise)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, roc_curve)
import json
import os
from typing import Dict, Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from tabular_preprocessing import prepare_readmission_data


class TabularDataset(Dataset):
    """PyTorch dataset for tabular data"""
    
    def __init__(self, X_cat, X_cont, y):
        self.X_cat = torch.LongTensor(X_cat)
        self.X_cont = torch.FloatTensor(X_cont)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X_cat[idx], self.X_cont[idx], self.y[idx]


class SAINT(nn.Module):
    """
    SAINT: Self-Attention and Intersample Attention Transformer
    
    Architecture:
    1. Embedding layer for categorical and continuous features
    2. Self-attention across features (what features are important)
    3. Intersample attention across batch samples (what similar patients exist)
    4. Feed-forward network for classification
    """
    
    def __init__(self, categories, num_continuous, dim=32, depth=6, heads=8,
                 dim_head=16, attn_dropout=0.1, ff_dropout=0.1, num_classes=2):
        """
        Args:
            categories: List of cardinalities for categorical features
            num_continuous: Number of continuous features
            dim: Embedding dimension
            depth: Number of transformer blocks
            heads: Number of attention heads
            dim_head: Dimension per attention head
            attn_dropout: Attention dropout rate
            ff_dropout: Feed-forward dropout rate
            num_classes: Number of output classes
        """
        super().__init__()
        
        self.num_categories = len(categories)
        self.num_continuous = num_continuous
        
        # Categorical embeddings
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_classes, dim) for num_classes in categories
        ])
        
        # Continuous feature projection
        self.cont_projection = nn.Linear(num_continuous, dim * num_continuous)
        
        # Total features after embedding
        total_features = self.num_categories + num_continuous
        
        # Transformer encoder blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(dim, heads, dim_head, attn_dropout, ff_dropout)
            for _ in range(depth)
        ])
        
        # Intersample attention blocks
        self.intersample_blocks = nn.ModuleList([
            IntersampleBlock(dim, heads, dim_head, attn_dropout)
            for _ in range(depth)
        ])
        
        # Classification head
        self.norm = nn.LayerNorm(dim)
        self.mlp_head = nn.Sequential(
            nn.Linear(dim * total_features, dim * 2),
            nn.ReLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * 2, num_classes)
        )
    
    def forward(self, x_cat, x_cont):
        """
        Args:
            x_cat: Categorical features [batch_size, num_categories]
            x_cont: Continuous features [batch_size, num_continuous]
        
        Returns:
            logits: [batch_size, num_classes]
        """
        batch_size = x_cat.size(0)
        
        # Embed categorical features
        cat_embeds = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
        cat_embeds = torch.stack(cat_embeds, dim=1)  # [batch, num_cat, dim]
        
        # Project continuous features
        cont_embeds = self.cont_projection(x_cont)  # [batch, dim * num_cont]
        cont_embeds = cont_embeds.view(batch_size, self.num_continuous, -1)  # [batch, num_cont, dim]
        
        # Concatenate all features
        x = torch.cat([cat_embeds, cont_embeds], dim=1)  # [batch, total_features, dim]
        
        # Apply transformer and intersample attention blocks alternately
        for transformer_block, intersample_block in zip(self.transformer_blocks, self.intersample_blocks):
            # Self-attention across features
            x = transformer_block(x)
            
            # Intersample attention across batch
            x = intersample_block(x)
        
        # Flatten and classify
        x = x.reshape(batch_size, -1)  # [batch, total_features * dim]
        logits = self.mlp_head(x)
        
        return logits


class TransformerBlock(nn.Module):
    """Standard transformer block with self-attention"""
    
    def __init__(self, dim, heads, dim_head, attn_dropout, ff_dropout):
        super().__init__()
        
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=attn_dropout,
            batch_first=True
        )
        
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * 4, dim)
        )
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        
        # Feed-forward
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x


class IntersampleBlock(nn.Module):
    """Intersample attention block (attends across batch dimension)"""
    
    def __init__(self, dim, heads, dim_head, attn_dropout):
        super().__init__()
        
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=attn_dropout,
            batch_first=True
        )
        
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x):
        """
        x: [batch, features, dim]
        Transpose to attend across batch dimension
        """
        # Transpose: [features, batch, dim]
        x = x.transpose(0, 1)
        
        # Intersample attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        
        # Transpose back: [batch, features, dim]
        x = x.transpose(0, 1)
        
        return x


class SAINTTrainer:
    """Trainer class for SAINT model"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
    
    def train_epoch(self, train_loader, criterion, optimizer):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for x_cat, x_cont, y in train_loader:
            x_cat = x_cat.to(self.device)
            x_cont = x_cont.to(self.device)
            y = y.to(self.device)
            
            optimizer.zero_grad()
            logits = self.model(x_cat, x_cont)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, data_loader, criterion):
        """Evaluate model"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for x_cat, x_cont, y in data_loader:
                x_cat = x_cat.to(self.device)
                x_cont = x_cont.to(self.device)
                y = y.to(self.device)
                
                logits = self.model(x_cat, x_cont)
                loss = criterion(logits, y)
                
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                total_loss += loss.item()
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        # Calculate AUC
        all_probs = np.array(all_probs)
        if all_probs.shape[1] == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr')
        
        return avg_loss, accuracy, auc, all_preds, all_probs
    
    def fit(self, train_loader, val_loader, epochs=50, lr=1e-3, patience=10):
        """Train model with early stopping"""
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        
        best_val_auc = 0
        patience_counter = 0
        
        print("Training SAINT model...")
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc, val_auc, _, _ = self.evaluate(val_loader, criterion)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_auc'].append(val_auc)
            
            scheduler.step(val_auc)
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f}, "
                  f"Val AUC: {val_auc:.4f}")
            
            # Early stopping
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                self.save_checkpoint('saint_outputs/best_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.load_checkpoint('saint_outputs/best_model.pt')
        print(f"✓ Training completed. Best Val AUC: {best_val_auc:.4f}")
        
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
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2, color='green')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # AUC
    axes[2].plot(history['val_auc'], label='Val AUC', linewidth=2, color='orange')
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('AUC', fontsize=12)
    axes[2].set_title('Validation AUC', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training curves saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix_and_roc(y_true, y_pred, y_probs, save_path_cm=None, save_path_roc=None):
    """Plot confusion matrix and ROC curve"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('SAINT Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('Actual', fontsize=12)
    
    # ROC curve (for binary classification)
    if y_probs.shape[1] == 2:
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        auc = roc_auc_score(y_true, y_probs[:, 1])
        axes[1].plot(fpr, tpr, linewidth=2, label=f'AUC = {auc:.4f}')
        axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        axes[1].set_xlabel('False Positive Rate', fontsize=12)
        axes[1].set_ylabel('True Positive Rate', fontsize=12)
        axes[1].set_title('ROC Curve', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path_cm:
        plt.savefig(save_path_cm, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix and ROC saved to {save_path_cm}")
    
    plt.show()


def main():
    """Main training pipeline for SAINT"""
    print("="*60)
    print("SAINT Training Pipeline - Readmission Risk Prediction")
    print("="*60)
    
    # Prepare data
    print("\n1. Loading and preparing data...")
    data = prepare_readmission_data()
    (X_cat_train, X_cont_train, y_train,
     X_cat_val, X_cont_val, y_val,
     X_cat_test, X_cont_test, y_test,
     preprocessor) = data
    
    print(f"✓ Data loaded")
    print(f"  Training samples: {len(y_train)}")
    print(f"  Validation samples: {len(y_val)}")
    print(f"  Test samples: {len(y_test)}")
    print(f"  Categorical features: {X_cat_train.shape[1]}")
    print(f"  Continuous features: {X_cont_train.shape[1]}")
    print(f"  Classes: {np.unique(y_train)}")
    
    # Create dataloaders
    print("\n2. Creating data loaders...")
    train_dataset = TabularDataset(X_cat_train, X_cont_train, y_train)
    val_dataset = TabularDataset(X_cat_val, X_cont_val, y_val)
    test_dataset = TabularDataset(X_cat_test, X_cont_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    # Initialize model
    print("\n3. Initializing SAINT model...")
    categories = preprocessor.get_categorical_dims()
    num_continuous = X_cont_train.shape[1]
    num_classes = preprocessor.get_num_classes()
    
    model = SAINT(
        categories=categories,
        num_continuous=num_continuous,
        dim=32,
        depth=4,
        heads=4,
        dim_head=8,
        attn_dropout=0.1,
        ff_dropout=0.1,
        num_classes=num_classes
    )
    
    print(f"✓ Model initialized")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\n4. Training model...")
    trainer = SAINTTrainer(model)
    history = trainer.fit(train_loader, val_loader, epochs=50, lr=1e-3, patience=10)
    
    # Evaluate on test set
    print("\n5. Evaluating on test set...")
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_auc, test_preds, test_probs = trainer.evaluate(test_loader, criterion)
    
    # Calculate detailed metrics
    metrics = {
        'accuracy': test_acc,
        'precision': precision_score(y_test, test_preds, average='weighted', zero_division=0),
        'recall': recall_score(y_test, test_preds, average='weighted', zero_division=0),
        'f1_score': f1_score(y_test, test_preds, average='weighted', zero_division=0),
        'auc': test_auc
    }
    
    print("\n" + "="*60)
    print("Test Set Performance:")
    print("="*60)
    for metric, value in metrics.items():
        print(f"{metric.upper():.<30} {value:.4f}")
    
    # Save results
    print("\n6. Saving results...")
    os.makedirs('saint_outputs', exist_ok=True)
    
    # Save metrics
    with open('saint_outputs/saint_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save predictions
    results_df = pd.DataFrame({
        'true_label': y_test,
        'predicted_label': test_preds,
        'probability_class_0': test_probs[:, 0],
        'probability_class_1': test_probs[:, 1] if test_probs.shape[1] > 1 else 0
    })
    results_df.to_csv('saint_outputs/saint_predictions.csv', index=False)
    
    # Save confusion matrix
    cm = confusion_matrix(y_test, test_preds)
    pd.DataFrame(cm).to_csv('saint_outputs/saint_confusion_matrix.csv', index=False)
    
    # Plot results
    print("\n7. Generating visualizations...")
    plot_training_curves(history, save_path='saint_outputs/saint_training_curves.png')
    plot_confusion_matrix_and_roc(y_test, test_preds, test_probs,
                                  save_path_cm='saint_outputs/saint_confusion_matrix_and_roc.png')
    
    print("\n" + "="*60)
    print("✓ SAINT Training Pipeline Completed Successfully!")
    print("="*60)
    print(f"\nResults saved in: saint_outputs/")
    print(f"  - Metrics: saint_metrics.json")
    print(f"  - Predictions: saint_predictions.csv")
    print(f"  - Model: best_model.pt")


if __name__ == '__main__':
    main()
