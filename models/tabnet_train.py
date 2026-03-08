"""
TabNet Model Implementation
For Feature Importance and Interpretable Predictions

TabNet uses sequential attention to select features at each decision step,
providing built-in interpretability through feature importance scores.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.metrics import Metric
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import json
import os
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

from tabular_preprocessing import prepare_feature_importance_data


class TabNetTrainer:
    """
    Wrapper class for training and evaluating TabNet models
    """
    
    def __init__(self, n_d=64, n_a=64, n_steps=5, gamma=1.5, 
                 n_independent=2, n_shared=2, lambda_sparse=1e-3):
        """
        Initialize TabNet with architecture parameters
        
        Args:
            n_d: Width of decision prediction layer
            n_a: Width of attention embedding
            n_steps: Number of sequential attention steps
            gamma: Coefficient for feature reuse
            n_independent: Number of independent GLU layers
            n_shared: Number of shared GLU layers
            lambda_sparse: Sparsity regularization
        """
        self.model_params = {
            'n_d': n_d,
            'n_a': n_a,
            'n_steps': n_steps,
            'gamma': gamma,
            'n_independent': n_independent,
            'n_shared': n_shared,
            'lambda_sparse': lambda_sparse,
            'optimizer_fn': torch.optim.Adam,
            'optimizer_params': dict(lr=2e-2),
            'scheduler_fn': torch.optim.lr_scheduler.StepLR,
            'scheduler_params': dict(step_size=10, gamma=0.9),
            'mask_type': 'sparsemax',
            'verbose': 1
        }
        self.model = None
        self.feature_names = None
        self.categorical_dims = None
    
    def train(self, X_cat_train, X_cont_train, y_train,
              X_cat_val, X_cont_val, y_val,
              categorical_dims, categorical_idxs,
              max_epochs=200, patience=20, batch_size=256):
        """
        Train TabNet model
        
        Args:
            X_cat_train, X_cont_train, y_train: Training data
            X_cat_val, X_cont_val, y_val: Validation data
            categorical_dims: List of categorical feature cardinalities
            categorical_idxs: Indices of categorical features in combined X
            max_epochs: Maximum training epochs
            patience: Early stopping patience
            batch_size: Batch size for training
        """
        # Combine categorical and continuous features
        X_train = np.concatenate([X_cat_train, X_cont_train], axis=1)
        X_val = np.concatenate([X_cat_val, X_cont_val], axis=1)
        
        # Store metadata
        self.categorical_dims = categorical_dims
        n_cat = len(categorical_dims)
        self.feature_names = [f'cat_{i}' for i in range(n_cat)] + \
                            [f'cont_{i}' for i in range(X_cont_train.shape[1])]
        
        # Initialize model
        self.model = TabNetClassifier(
            cat_idxs=categorical_idxs,
            cat_dims=categorical_dims,
            cat_emb_dim=1,
            **self.model_params
        )
        
        # Train
        print("Training TabNet model...")
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_name=['val'],
            eval_metric=['accuracy'],  # Use accuracy for multi-class classification
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=False
        )
        
        print("✓ Training completed")
        return self.model.history
    
    def evaluate(self, X_cat_test, X_cont_test, y_test) -> Dict:
        """
        Evaluate model and return metrics
        """
        X_test = np.concatenate([X_cat_test, X_cont_test], axis=1)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        # AUC for binary or multi-class
        try:
            if y_pred_proba.shape[1] == 2:
                metrics['auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])
            else:
                metrics['auc'] = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
        except Exception as e:
            print(f"Could not calculate AUC: {e}")
            metrics['auc'] = None
        
        return metrics, y_pred, y_pred_proba
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Extract feature importance from TabNet
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        
        importance = self.model.feature_importances_
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        })
        df = df.sort_values('importance', ascending=False).reset_index(drop=True)
        
        return df
    
    def save_model(self, path: str):
        """Save trained model"""
        self.model.save_model(path)
        
        # Save metadata (exclude non-serializable items)
        serializable_params = {k: v for k, v in self.model_params.items() 
                              if k not in ['optimizer_fn', 'scheduler_fn']}
        metadata = {
            'feature_names': self.feature_names,
            'categorical_dims': self.categorical_dims,
            'model_params': serializable_params
        }
        with open(path + '_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model"""
        self.model = TabNetClassifier()
        self.model.load_model(path + '.zip')
        
        # Load metadata
        with open(path + '_metadata.json', 'r') as f:
            metadata = json.load(f)
        self.feature_names = metadata['feature_names']
        self.categorical_dims = metadata['categorical_dims']
        print(f"✓ Model loaded from {path}")


def plot_feature_importance(importance_df: pd.DataFrame, top_n=15, save_path=None):
    """
    Plot feature importance
    """
    top_features = importance_df.head(top_n)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
    plt.title(f'TabNet Feature Importance (Top {top_n})', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Feature importance plot saved to {save_path}")
    
    plt.show()


def plot_training_history(history, save_path=None):
    """
    Plot training history
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_0_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy
    if 'val_0_accuracy' in history:
        axes[1].plot(history['val_0_accuracy'], label='Val Accuracy', linewidth=2, color='green')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training history plot saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('TabNet Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
    
    plt.show()


def main():
    """
    Main training pipeline for TabNet
    """
    print("="*60)
    print("TabNet Training Pipeline - Feature Importance Analysis")
    print("="*60)
    
    # Prepare data
    print("\n1. Loading and preparing data...")
    data = prepare_feature_importance_data()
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
    
    # Initialize trainer
    print("\n2. Initializing TabNet model...")
    trainer = TabNetTrainer(
        n_d=32,
        n_a=32,
        n_steps=3,
        gamma=1.3,
        n_independent=2,
        n_shared=2,
        lambda_sparse=1e-3
    )
    
    # Train model
    print("\n3. Training model...")
    categorical_dims = preprocessor.get_categorical_dims()
    categorical_idxs = list(range(len(categorical_dims)))
    
    history = trainer.train(
        X_cat_train, X_cont_train, y_train,
        X_cat_val, X_cont_val, y_val,
        categorical_dims=categorical_dims,
        categorical_idxs=categorical_idxs,
        max_epochs=100,
        patience=15,
        batch_size=256
    )
    
    # Evaluate
    print("\n4. Evaluating model...")
    metrics, y_pred, y_pred_proba = trainer.evaluate(X_cat_test, X_cont_test, y_test)
    
    print("\n" + "="*60)
    print("Test Set Performance:")
    print("="*60)
    for metric, value in metrics.items():
        if value is not None:
            print(f"{metric.upper():.<30} {value:.4f}")
    
    # Feature importance
    print("\n5. Extracting feature importance...")
    importance_df = trainer.get_feature_importance()
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))
    
    # Save results
    print("\n6. Saving results...")
    os.makedirs('tabnet_outputs', exist_ok=True)
    
    # Save metrics
    with open('tabnet_outputs/tabnet_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save feature importance
    importance_df.to_csv('tabnet_outputs/tabnet_feature_importance.csv', index=False)
    
    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm).to_csv('tabnet_outputs/tabnet_confusion_matrix.csv', index=False)
    
    # Save model
    trainer.save_model('tabnet_outputs/tabnet_model')
    
    # Plot results
    print("\n7. Generating visualizations...")
    plot_feature_importance(importance_df, top_n=15, 
                           save_path='tabnet_outputs/tabnet_feature_importance.png')
    plot_training_history(history, 
                         save_path='tabnet_outputs/tabnet_training_history.png')
    
    class_names = [f'Class {i}' for i in range(len(np.unique(y_test)))]
    plot_confusion_matrix(y_test, y_pred, class_names,
                         save_path='tabnet_outputs/tabnet_confusion_matrix.png')
    
    print("\n" + "="*60)
    print("✓ TabNet Training Pipeline Completed Successfully!")
    print("="*60)
    print(f"\nResults saved in: tabnet_outputs/")
    print(f"  - Metrics: tabnet_metrics.json")
    print(f"  - Feature Importance: tabnet_feature_importance.csv")
    print(f"  - Model: tabnet_model.zip")


if __name__ == '__main__':
    main()
