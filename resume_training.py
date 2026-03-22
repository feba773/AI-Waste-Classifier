import os
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# Import helper functions from your main script
from train_waste_classifier import get_data_generators, evaluate_model, export_and_convert

def resume_training():
    dataset_dir = 'dataset'
    model_path = 'model_output/waste_classifier.keras'
    export_dir = 'model_output_pushed'
    
    if not os.path.exists(model_path):
        print(f"Error: Could not find {model_path}. Please run train_waste_classifier.py first.")
        return
        
    print(f"--- Loading existing ~85% model from {model_path} ---")
    model = tf.keras.models.load_model(model_path)
    
    print("--- Loading datasets ---")
    train_gen, val_gen, test_gen = get_data_generators(dataset_dir, batch_size=16)
    
    classes = np.unique(train_gen.classes)
    class_weights = compute_class_weight('balanced', classes=classes, y=train_gen.classes)
    class_weight_dict = dict(enumerate(class_weights))
    
    # Unfreeze ALL layers for maximum adaptation (brute force push to 90%)
    for layer in model.layers:
        layer.trainable = True
        
    # Keep BatchNormalization frozen to preserve running means/variances
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            
    # Compile with an even LOWER learning rate to carefully step toward the 90%+ minimum
    print("--- Compiling model for extended fine-tuning ---")
    model.compile(optimizer=Adam(learning_rate=1e-6), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
                  
    # Allow minimum learning rate to drop all the way to 1e-8 if it gets stuck
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-8)
    
    # Increase patience to 10 so it doesn't give up too early when fighting for the last few percentages
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    print("\n--- Phase 3: Resuming Training to Push Past 90% ---")
    model.fit(
        train_gen,
        epochs=50,
        validation_data=val_gen,
        callbacks=[early_stopping, reduce_lr],
        class_weight=class_weight_dict
    )
    
    print("\n--- Evaluating Resumed Model ---")
    evaluate_model(model, test_gen)
    
    print(f"\n--- Exporting pushed models to '{export_dir}' ---")
    export_and_convert(model, export_dir)
    print("Done! You can now use the models in the 'model_output_pushed' folder.")

if __name__ == "__main__":
    resume_training()
