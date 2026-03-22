import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from train_waste_classifier import get_data_generators

def main():
    # Load generators
    _, _, test_gen = get_data_generators('dataset', batch_size=16)
    
    # Load the trained model
    print("Loading model...")
    model = tf.keras.models.load_model('model_output/waste_classifier.keras')
    
    # Evaluate
    print("Evaluating...")
    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\n--- Metrics ---")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Loss: {loss:.4f}\n")
    
    print("Running predictions for detailed report...")
    preds = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes
    classes = list(test_gen.class_indices.keys())
    
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == '__main__':
    main()
