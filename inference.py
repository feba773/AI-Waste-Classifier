import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

def load_tflite_model(model_path):
    # Initialize the TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

def predict_image(interpreter, img_path, class_names=['glass', 'metal', 'paper', 'plastic']):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # 1. Load and preprocess image (MobileNetV2 expects 224x224)
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    
    # 2. Apply MobileNetV2 preprocessing (scales pixels to [-1, 1])
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # 3. Feed inference model
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    
    # 4. Extrapolate predictions
    output_data = interpreter.get_tensor(output_details[0]['index'])
    prediction_idx = np.argmax(output_data[0])
    confidence = output_data[0][prediction_idx]
    
    return class_names[prediction_idx], confidence

import os
import random
import matplotlib.pyplot as plt

def test_all_categories(interpreter, test_dir='dataset/test', class_names=['glass', 'metal', 'paper', 'plastic']):
    plt.figure(figsize=(12, 10))
    
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.exists(cls_dir):
            continue
            
        # Get random image from this category
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not images:
            continue
            
        test_img_name = random.choice(images)
        test_image_path = os.path.join(cls_dir, test_img_name)
        
        # Predict Class and Confidence
        predicted_class, conf = predict_image(interpreter, test_image_path, class_names)
        
        # Render image and results
        img = image.load_img(test_image_path)
        plt.subplot(2, 2, idx + 1)
        plt.imshow(img)
        
        # Set title color to Green if Correct, Red if Incorrect
        title_color = 'green' if predicted_class == cls else 'red'
        plt.title(f"True: {cls}\nPred: {predicted_class} ({conf*100:.1f}%)", color=title_color, fontsize=14, fontweight='bold')
        plt.axis('off')
        
    plt.tight_layout()
    output_png = 'inference_results.png'
    plt.savefig(output_png)
    print(f"\nVisual results generated and saved to '{output_png}'.")
    plt.show() # Attempt to show pop-up inside IDE if supported

if __name__ == "__main__":
    tflite_model_path = "model_output/waste_classifier_quantized.tflite"
    
    try:
        print("Loading lightweight TFLite model...")
        interpreter = load_tflite_model(tflite_model_path)
        print("Model loaded! Predicting 4 random items from your test set...")
        
        test_all_categories(interpreter)
        
    except Exception as e:
        print(f"Error during inference: {e}")
