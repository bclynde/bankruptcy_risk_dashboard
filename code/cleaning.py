"""
Data cleaning and preprocessing module for bankruptcy prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    """Load bankruptcy dataset from CSV."""
    df = pd.read_csv(filepath)
    return df


def clean_data(df):
    """
    Clean the dataset: handle missing values, outliers, etc.
    """
    # Handle missing values
    df = df.dropna()
    
    # Remove duplicates if any
    df = df.drop_duplicates()
    
    return df


def preprocess_features(df):
    """
    Separate features and target, handle encoding if needed.
    """
    X = df.drop('Bankrupt?', axis=1)
    y = df['Bankrupt?']
    
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """Standardize features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def prepare_data(filepath, test_size=0.2, random_state=42):
    """
    Complete pipeline: load, clean, preprocess, split, and scale data.
    """
    df = load_data(filepath)
    df = clean_data(df)
    X, y = preprocess_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns
