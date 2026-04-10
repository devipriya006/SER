import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os
from tensorflow.keras.models import load_model

def plot_confusion_matrix(y_true, y_pred, classes):
    """Draws a heatmap showing which emotions the model confuses."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Emotion Confusion Matrix')
    plt.ylabel('Actual Emotion (What it really was)')
    plt.xlabel('Predicted Emotion (What the AI guessed)')
    plt.tight_layout()
    plt.show()

def evaluate_model():
    print("Loading data and model for evaluation...")
    
    # Load the test data (We need the raw arrays to test the model)
    X = np.load('../X.npy')
    y = np.load('../y.npy')
    
    # We have to split and normalize it exactly the same way as train.py
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from tensorflow.keras.utils import to_categorical
    
    X = np.expand_dims(X, axis=-1)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
    
    # Normalize using training mean/std
    mean = np.mean(X_train)
    std = np.std(X_train)
    X_test = (X_test - mean) / std
    
    # Load the trained brain
    model = load_model('../models/ser_model.keras')
    classes = np.load('../models/classes.npy')
    
    print("Running predictions on the test dataset...")
    # Get the AI's guesses
    y_pred_probs = model.predict(X_test, verbose=0)
    
    # Convert probabilities (e.g., [0.1, 0.8, 0.1]) to exact class indexes (e.g., [1])
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Print the text report
    print("\n--- Detailed Accuracy Report ---")
    print(classification_report(y_true_classes, y_pred_classes, target_names=classes))
    
    # Draw the Heatmap
    plot_confusion_matrix(y_true_classes, y_pred_classes, classes)

if __name__ == '__main__':
    evaluate_model()