import os
import numpy as np
from PIL import Image

def create_image(color, path):
    # Create a 224x224 RGB image with a solid color + some random noise
    img_array = np.random.randint(0, 50, (224, 224, 3), dtype=np.uint8)
    img_array[:, :, 0] += color[0]
    img_array[:, :, 1] += color[1]
    img_array[:, :, 2] += color[2]
    img_array = np.clip(img_array, 0, 255)
    img = Image.fromarray(img_array, 'RGB')
    img.save(path)

def create_dummy_dataset(base_dir='dataset', num_train=20, num_test=5):
    classes = {
        'plastic': [200, 50, 50],   # Reddish
        'glass': [50, 200, 50],   # Greenish
        'metal': [50, 50, 200],    # Blueish
        'paper': [200, 200, 50]    # Yellowish
    }
    
    for split, count in [('train', num_train), ('test', num_test)]:
        for cls, color in classes.items():
            dir_path = os.path.join(base_dir, split, cls)
            os.makedirs(dir_path, exist_ok=True)
            
            for i in range(count):
                file_path = os.path.join(dir_path, f"{cls}_{split}_{i}.jpg")
                create_image(color, file_path)
    
    print(f"Dummy dataset created at '{os.path.abspath(base_dir)}'")

if __name__ == '__main__':
    create_dummy_dataset()
