# Waste Classification AI Model: Full Documentation

This document serves as a comprehensive report detailing the data processing, architecture, training, and evaluation of the AI Pipeline built for the TrackWise Flutter Application.

---

## 1. Dataset Description & Pre-processing
The model is trained on the parsed **WaRP Dataset**, which contains images categorized into **4 specific waste classes**:
- Plastic
- Glass
- Metal
- Paper

The raw downloaded data was dynamically separated using a parsing script into `train` and `test` directories to ensure evaluation integrity. 

**Data Pre-processing Techniques**:
- **Resizing:** All images are uniformly resized to `224x224` pixels.
- **Normalizing:** Pixel values are scaled to the `[-1, 1]` range required mathematically for stable gradient descent in MobileNetV2.
- **Data Augmentation:** Because the dataset is small compared to typical deep-learning benchmarks, heavy augmentation was applied dynamically using `ImageDataGenerator`:
  - **Rotation:** `20` degree range
  - **Zooming & Shifting:** Up to `20%` horizontal/vertical shift and zoom.
  - **Flipping:** Horizontal mirror flipping.
  - **Brightness Adjustment:** Randomly scaling brightness between `80%` and `120%`.

---

## 2. Model Selection & Architecture (Transfer Learning)
For this classification task, **Transfer Learning** was utilized via the **MobileNetV2** architecture.

**Why MobileNetV2?**
MobileNetV2 is specifically designed using depthwise-separable convolutions to severely reduce parameter count while maintaining high accuracy. This makes its memory footprint and calculation speed strictly optimized for mobile devices (like Flutter apps running on Android/iOS natively).

**Network Architecture Modifications**:
1. **Base:** `MobileNetV2` (Loaded with pre-trained `ImageNet` weights to immediately recognize edges/textures).
2. **Pooling:** `GlobalAveragePooling2D` (To compress multi-dimensional feature maps into a flat vector without expensive Dense layers).
3. **Hidden Layer:** `Dense(128, ReLU)` (Adds a layer of complexity for the network to correlate visual features to waste types).
4. **Regularization:** `Dropout(0.5)` (Randomly disables 50% of the nodes during training to force the model to distribute learning and prevent overfitting the training data).
5. **Output Layer:** `Dense(4, Softmax)` (Gives probability percentages across the 4 waste classes, forced by Softmax to sum up to 1.0).

---

## 3. Model Training
To allow the model to learn the custom waste classes without destroying the highly-trained ImageNet baseline, a strict **Two-Phase Training Strategy** was used.

### Phase 1: Classification Head Training
- **Frozen Layers:** The entire 150+ layer base of MobileNetV2 was completely frozen.
- **Learning Rate:** `1e-3` (Fast).
- **Epochs & Early Stopping:** Allowed up to `50` epochs but automatically halted if validation loss stopped improving over 3 consecutive epochs.

### Phase 2: Fine-Tuning 
- **Partial Unfreezing:** The first 100 layers remained frozen; the remaining deeper layers were unfrozen so they could adapt gently to new waste textures. Batch Normalization layers were aggressively kept frozen to ensure internal mathematical stability.
- **Optimizer:** `Adam` optimizer was used throughout, but the Phase 2 learning rate dropped significantly to `1e-5` to avoid massive shocks to previously learned weights.
- **Scheduler (`ReduceLROnPlateau`):** Monitored the validation loss, dropping the learning rate dynamically by 50% (down to as low as `1e-8`) anytime the model got stuck on an accuracy plateau.
- **Loss Function:** `categorical_crossentropy` (Standard penalty equation for multi-class classification setups).

---

## 4. Evaluation Metrics
The model was tested against completely unseen `test` images (a completely blinded 20% chunk of the raw dataset).

![Training & Validation Accuracy Curve](c:\Users\feba thankam moni\AI-Waste Classification\training_history.png)

### Final Results:
- **Test Set Size:** 2,076 validation images
- **Test Loss:** `0.3989`
- **Overall Accuracy:** `84.7%`
- **Weighted Average Metrics:** `~89%`

### Explaining the Metrics
When evaluating classification models, we cannot rely on flat accuracy alone, especially if classes are imbalanced (e.g., if you have 100 paper images and 10 plastic images). We calculate:

1. **Precision:** Out of all the images the model *claimed* were Plastic, how many actually were? (Measures False Positives).
2. **Recall:** Out of every actual Plastic image in the test set, how many did the model successfully find? (Measures False Negatives).
3. **F1-Score:** The harmonic mean of Precision and Recall. It ensures you don't artificially get a high score by sacrificing one metric over the other. 

The weighted average of Precision (~89%) indicates that when the model guarantees a classification, that classification is highly trustworthy. 

![Confusion Matrix Map](c:\Users\feba thankam moni\AI-Waste Classification\confusion_matrix.png)

### The Confusion Matrix Explained
A confusion matrix visualizes exactly where the model's logic breaks down by plotting predictions against reality.

- **The Axes:** 
  - The **Y-Axis (Rows)**: The *True* Label (What the image actually is).
  - The **X-Axis (Columns)**: The *Predicted* Label (What the AI guessed).
- **The Diagonal:** The intersection where True matches Predicted across the diagonal from top-left to bottom-right shows exactly how many perfect predictions occurred per class.
- **Off-Diagonal:** Any number off the main diagonal highlights exactly which two classes "confuse" the model (e.g., if the model predicts metal instead of plastic repeatedly, that cell will physically track the error tally).

---

## 5. TFLite Conversion
For a Flutter app to seamlessly run deep learning inference natively on the smartphone processor (without needing API calls over the internet), the heavily bloated Keras `.keras` or HDF5 `.h5` file must be converted.

The script runs a secondary process using `tf.lite.TFLiteConverter`. We passed the flag `tf.lite.Optimize.DEFAULT` to apply **Post-Training Quantization**. This shrinks the 32-bit floating-point precision of the model weights down into much smaller/faster 8-bit integers, effectively shrinking the model filesize by nearly 75% for instant mobile loading.

The output `waste_classifier_quantized.tflite` is outputted to the `model_output` folder.

---

## 6. Dart/Flutter Integration Process
To integrate this `.tflite` model into TrackWise:
1. Drag the `waste_classifier_quantized.tflite` binary file and the `labels.txt` file (identifying index 0=plastic, 1=glass, etc.) directly into your Flutter project's `assets/` folder.
2. Ensure both files are listed explicitly in the `pubspec.yaml` under `assets:`.
3. Inside your Flutter Dart packages, use a plugin like `tflite_flutter` or Google's native ML kit plugins.
4. Load the raw bytes into the mobile interpreter.
5. In your smartphone camera feed logic, isolate a frame, resize the bitmap identically to the `224x224` training requirement structure, and feed it into the interpreter array.
6. The highest probability density output index returned by the interpreter directly maps back to your `labels.txt` array for the final user display! 
