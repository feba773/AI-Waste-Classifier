import os
import shutil
import random

def categorize(path):
    path_lower = path.lower()
    
    # Using explicit mapping based on WaRP subfolder names
    if 'glass' in path_lower:
        return 'glass'
    elif 'bottle' in path_lower or 'canister' in path_lower or 'detergent' in path_lower:
        return 'plastic'
    elif 'cans' in path_lower:
        return 'metal'
    elif 'cardboard' in path_lower:
        return 'paper'
    return None

def sort_warp_dataset(source_dir, target_dir='dataset', split_ratio=0.8):
    classes = ['plastic', 'glass', 'metal', 'paper']
    
    if not os.path.exists(source_dir):
        print(f"Error: path '{source_dir}' does not exist.")
        return
        
    # Re-create empty dataset structure
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
        
    for cls in classes:
        os.makedirs(os.path.join(target_dir, 'train', cls), exist_ok=True)
        os.makedirs(os.path.join(target_dir, 'test', cls), exist_ok=True)
        
    warp_c_dir = os.path.join(source_dir, 'Warp-C')
    if not os.path.exists(warp_c_dir):
        # Fallback if the user gave the Warp-C directory directly
        warp_c_dir = source_dir 

    print(f"Scanning WaRP Dataset in '{warp_c_dir}'...")

    categorized_images = {cls: [] for cls in classes}
    
    for root, dirs, files in os.walk(warp_c_dir):
        cat = categorize(root)
        if cat:
            valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
            for f in files:
                if f.lower().endswith(valid_extensions):
                    src_path = os.path.join(root, f)
                    categorized_images[cat].append(src_path)
                    
    total_copied = 0
    for cls in classes:
        files = categorized_images[cls]
        if not files:
            print(f"Warning: No images found for category '{cls}'. Did you provide the right path?")
            continue
            
        random.shuffle(files)
        split_index = int(len(files) * split_ratio)
        train_files = files[:split_index]
        test_files = files[split_index:]
        
        print(f"Sorting '{cls}': {len(train_files)} to train, {len(test_files)} to test.")
        
        for idx, f in enumerate(train_files):
            ext = os.path.splitext(f)[1]
            dst = os.path.join(target_dir, 'train', cls, f"{cls}_train_{idx}{ext}")
            shutil.copy2(f, dst)
            total_copied += 1
            
        for idx, f in enumerate(test_files):
            ext = os.path.splitext(f)[1]
            dst = os.path.join(target_dir, 'test', cls, f"{cls}_test_{idx}{ext}")
            shutil.copy2(f, dst)
            total_copied += 1

    print(f"\nSuccessfully extracted and sorted {total_copied} images from WaRP into '{os.path.abspath(target_dir)}'!")
    print(f"You can now run 'python train_waste_classifier.py'!")

if __name__ == '__main__':
    # Parse the exact path the user gave
    raw_source_folder = r"C:\Users\feba thankam moni\Downloads\archive (6)"
    sort_warp_dataset(raw_source_folder)
