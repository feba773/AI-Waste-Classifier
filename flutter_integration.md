# Flutter Integration Guide for TrackWise Waste Classifier

To integrate your trained TensorFlow Lite (`waste_classifier_quantized.tflite`) model into the TrackWise Flutter app, follow these steps perfectly optimized for performance.

## 1. Add Dependencies
Open `pubspec.yaml` in your Flutter project and add requirements for the `tflite_flutter` plugin and image processing:

```yaml
dependencies:
  flutter:
    sdk: flutter
  tflite_flutter: ^0.10.4  # Core TFLite library
  image_picker: ^1.0.4     # For capturing images utilizing camera/gallery
  image: ^4.1.3            # For decoding and resizing images
```

## 2. Add Model and Labels
1. Create an `assets` folder at the root of your Flutter project.
2. Copy the exported `waste_classifier_quantized.tflite` into the `assets` folder.
3. Create a `labels.txt` file in the `assets` folder containing your class names, each on a new line matching the training order:
   ```text
   glass
   metal
   paper
   plastic
   ```
4. Update `pubspec.yaml` to include your new assets:
```yaml
flutter:
  assets:
    - assets/waste_classifier_quantized.tflite
    - assets/labels.txt
```

## 3. Implement Classifier Logics in Dart
Create a new file `waste_classifier.dart` and insert the following class to handle model initialization and inference workflows.

```dart
import 'dart:io';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class WasteClassifier {
  Interpreter? _interpreter;
  List<String>? _labels;

  // Initialize and load the model
  Future<void> loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/waste_classifier_quantized.tflite');
      String labelData = await rootBundle.loadString('assets/labels.txt');
      _labels = labelData.split('\n').where((label) => label.trim().isNotEmpty).toList();
      print('Model loaded successfully');
    } catch (e) {
      print('Error loading model: $e');
    }
  }

  // Handle predictions on an image file
  Future<String> classifyImage(File imagePath) async {
    if (_interpreter == null) {
      return "Model not loaded";
    }

    // 1. Load image and resize to 224x224 (The exact size MobileNetV2 uses)
    var imageBytes = await imagePath.readAsBytes();
    img.Image? originalImage = img.decodeImage(imageBytes);
    img.Image resizedImage = img.copyResize(originalImage!, width: 224, height: 224);

    // 2. Preprocess image (MobileNetV2: input range [-1, 1])
    // The dimensions of our input matrix are: [1 batch, 224 height, 224 width, 3 channels]
    var input = List.generate(
        1, (i) => List.generate(
            224, (j) => List.generate(
                224, (k) => List.filled(3, 0.0))));
    
    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        var pixel = resizedImage.getPixel(x, y);
        // Normalize 0-255 pixels to [-1, 1] format identically reproducing Keras preprocess_input
        input[0][y][x][0] = (pixel.r / 127.5) - 1.0;
        input[0][y][x][1] = (pixel.g / 127.5) - 1.0;
        input[0][y][x][2] = (pixel.b / 127.5) - 1.0;
      }
    }

    // 3. Define output shape [1 batch, 4 classes]
    var output = List.filled(1 * 4, 0.0).reshape([1, 4]);

    // 4. Run inference
    _interpreter!.run(input, output);

    // 5. Output mapping
    List<double> probabilities = output[0];
    int maxIndex = 0;
    double maxProbability = probabilities[0];
    
    for (int i = 1; i < probabilities.length; i++) {
        if (probabilities[i] > maxProbability) {
            maxProbability = probabilities[i];
            maxIndex = i;
        }
    }

    String predictedLabel = _labels![maxIndex];
    return "Class: $predictedLabel (Confidence: ${(maxProbability * 100).toStringAsFixed(2)}%)";
  }

  // Do not forget to dispose resources on widget unmounts
  void dispose() {
    _interpreter?.close();
  }
}
```

## 4. Connecting With Flutter UI
You can inject `WasteClassifier` directly into the UI. Use a button to trigger `ImagePicker()` and handle the inference.

```dart
// Basic Workflow Implementation Example
WasteClassifier classifier = WasteClassifier();
await classifier.loadModel();

final ImagePicker picker = ImagePicker();
final XFile? image = await picker.pickImage(source: ImageSource.camera);

if (image != null) {
  String results = await classifier.classifyImage(File(image.path));
  print(results); // Display `results` on the UI
}
```

### Tips for Optimizing Mobile Inference:
* In your view architecture, initiate the `WasteClassifier` exactly once and reuse it so the model does not continuously get read off memory.
* `tflite_flutter` supports neural network APIs (NNAPI for Android) implicitly utilizing hardware accelerators optimizing predictions down to a few milliseconds.
