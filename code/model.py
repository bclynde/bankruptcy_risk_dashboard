"""
Logistic regression model for bankruptcy prediction.
"""

import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)


class BankruptcyPredictor:
    """Logistic regression model for predicting bankruptcy risk."""
    
    def __init__(self, random_state=42):
        """Initialize the logistic regression model."""
        self.model = LogisticRegression(random_state=random_state, max_iter=1000)
        self.metrics = {}
    
    def train(self, X_train, y_train):
        """Train the logistic regression model."""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """Make predictions on new data."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions."""
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance on test set."""
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        return self.metrics
    
    def save_model(self, filepath):
        """Save trained model to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load_model(self, filepath):
        """Load model from disk."""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        return self


def train_and_evaluate_model(X_train, X_test, y_train, y_test):
    """
    Train logistic regression model and evaluate performance.
    Returns trained model and metrics dictionary.
    """
    predictor = BankruptcyPredictor()
    predictor.train(X_train, y_train)
    metrics = predictor.evaluate(X_test, y_test)
    
    return predictor, metrics
