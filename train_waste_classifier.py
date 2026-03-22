import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow_model_optimization as tfmot
import matplotlib.pyplot as plt

# 1. Dataset Preparation
def prepare_dataset(source_dir, target_dir, image_size=(224, 224), split_ratio=0.8):
    """
    Load the WaRP dataset and organize it into a clean train/test structure.
    Users should customize the paths here based on how the WaRP dataset was downloaded.
    """
    classes = ['plastic', 'glass', 'metal', 'paper']
    
    for cls in classes:
        os.makedirs(os.path.join(target_dir, 'train', cls), exist_ok=True)
        os.makedirs(os.path.join(target_dir, 'test', cls), exist_ok=True)
        
    print("WARNING: Dataset copying logic needs to be implemented depending on your raw downloaded dataset structure.")
    print(f"Target structure created at: {target_dir}")

# 2. Data Preprocessing
def get_data_generators(dataset_dir, batch_size=16, image_size=(224, 224)):
    train_dir = os.path.join(dataset_dir, 'train')
    test_dir = os.path.join(dataset_dir, 'test')
    
    # Normalizer for MobileNetV2 requires inputs between [-1, 1] 
    # Provided by MobileNetV2 preprocess_input function
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        validation_split=0.2 # use dataset from train for validation
    )

    test_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        seed=42
    )

    validation_generator = test_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        seed=42
    )
    
    # Initialize Test generator
    if os.path.exists(test_dir) and len(os.listdir(test_dir)) > 0:
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
    else:
        test_generator = validation_generator

    return train_generator, validation_generator, test_generator

# 3. Model Architecture
def build_model(num_classes=4):
    # Load pretrained ImageNet weights, exclude the classification head
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

# 4. Training
def train_model(model, train_generator, validation_generator, class_weight_dict=None, epochs=50):
    # Phase 1: Train Classification Head
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=3, 
        restore_best_weights=True
    )
    
    print("\n--- Phase 1: Training Classification Head ---")
    history1 = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=[early_stopping],
        class_weight=class_weight_dict
    )
    
    # Phase 2: Fine-Tuning Top Layers
    print("\n--- Phase 2: Fine-Tuning Top Layers ---")
    # Fine-tune only from layer 100 onwards to prevent massive overfitting
    for layer in model.layers[:100]:
        layer.trainable = False
        
    for layer in model.layers[100:]:
        layer.trainable = True
        
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            
    model.compile(optimizer=Adam(learning_rate=1e-5), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
                  
    from tensorflow.keras.callbacks import ReduceLROnPlateau
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
                  
    early_stopping_ft = EarlyStopping(
        monitor='val_loss', 
        patience=8, 
        restore_best_weights=True
    )
    
    history2 = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=[early_stopping_ft, reduce_lr],
        class_weight=class_weight_dict
    )
    
    # Merge histories for plotting
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    
    plt.plot(acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.axvline(x=len(history1.epoch)-1, color='r', linestyle='--', label='Fine-Tuning Starts')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.ylim([0, 1.1])
    plt.legend(loc='lower right')
    plt.savefig('training_history.png')
    
    return model

# 5. Evaluation
def evaluate_model(model, test_generator):
    test_loss, test_acc = model.evaluate(test_generator)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}\n")
    
    predictions = model.predict(test_generator)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    
    classes = list(test_generator.class_indices.keys())
    
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

# 6. Model Optimization (Pruning)
def apply_pruning(model, train_generator, validation_generator):
    prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
    
    # Fine tune with pruning for a couple of epochs
    epochs = 2
    end_step = np.ceil(train_generator.samples / train_generator.batch_size).astype(np.int32) * epochs
    
    pruning_params = {
          'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
              initial_sparsity=0.50,
              final_sparsity=0.80,
              begin_step=0,
              end_step=end_step)
    }
    
    model_for_pruning = prune_low_magnitude(model, **pruning_params)
    
    model_for_pruning.compile(optimizer=Adam(learning_rate=1e-4),
                              loss='categorical_crossentropy',
                              metrics=['accuracy'])
                              
    callbacks = [
      tfmot.sparsity.keras.UpdatePruningStep()
    ]
    
    print("Fine-tuning model with pruning techniques...")
    model_for_pruning.fit(train_generator,
                          epochs=epochs,
                          validation_data=validation_generator,
                          callbacks=callbacks)
                          
    model_for_export = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
    return model_for_export

# 7 & 8. Export Model and TFLite Conversion
def export_and_convert(model, export_dir='model_output'):
    os.makedirs(export_dir, exist_ok=True)
    
    # Export 1: Keras (.keras)
    keras_path = os.path.join(export_dir, 'waste_classifier.keras')
    model.save(keras_path)
    print(f"Saved Keras model to {keras_path}")
    
    # Export 2: TensorFlow SavedModel
    saved_model_path = os.path.join(export_dir, 'saved_model')
    try:
        model.export(saved_model_path)
    except AttributeError:
        model.save(saved_model_path, save_format='tf')
    print(f"Saved TensorFlow SavedModel to {saved_model_path}")
    
    # Export 3 & Optimization 2: TFLite Conversion with Post-Training Quantization
    print("Converting to TFLite with Post-Training Quantization...")
    # TFLite converter works perfectly with raw model objects in memory
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(export_dir, 'waste_classifier_quantized.tflite')
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"Saved quantized TFLite model to {tflite_path}")

def main():
    dataset_dir = 'dataset' # Configure your dataset directory
    
    print("Starting AI Pipeline for TrackWise Waste Classification...")
    
    # Please structure your dataset according to `dataset_dir/train/Class`
    prepare_dataset('raw_data', dataset_dir)
    
    train_gen, val_gen, test_gen = get_data_generators(dataset_dir)
    
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(train_gen.classes)
    class_weights = compute_class_weight('balanced', classes=classes, y=train_gen.classes)
    class_weight_dict = dict(enumerate(class_weights))
    
    print("Building MobileNetV2 Model...")
    model = build_model(num_classes=train_gen.num_classes)
    
    print("Training Model...")
    model = train_model(model, train_gen, val_gen, class_weight_dict=class_weight_dict, epochs=50)
    
    print("Evaluating Model...")
    evaluate_model(model, test_gen)
    
    # Skip pruning to avoid Functional API ValueError in Keras 3
    # Just proceed to export the base model
    print("Exporting Models...")
    export_and_convert(model)
    
    print("Pipeline Complete. Models saved in 'model_output' directory.")

if __name__ == "__main__":
    main()
