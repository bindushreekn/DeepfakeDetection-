"""
Comprehensive test to determine model output order by testing real images.
"""
import tensorflow as tf
import numpy as np
import os
from PIL import Image

# Change to correct directory
os.chdir(r"C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main")

# Load model
print("Loading model...")
model = tf.keras.models.load_model('./models/deepfake2.keras')
print(f"✓ Model loaded. Output shape: {model.output_shape}\n")

# Test images - one should be REAL, one should be FAKE
test_images = [
    ("FaceForensics example (LIKELY DEEPFAKE)", r"C:\Users\User\Downloads\FaceForensics-master\FaceForensics-master\images\ex_deepfakes.png"),
    ("FaceForensics original (LIKELY REAL)", r"C:\Users\User\Downloads\FaceForensics-master\FaceForensics-master\images\ex_original.png"),
]

print("=" * 80)
print("TESTING WITH REAL IMAGES TO DETERMINE OUTPUT ORDER")
print("=" * 80)

for label, img_path in test_images:
    print(f"\n{label}")
    print(f"Path: {img_path}")
    
    if not os.path.exists(img_path):
        print("❌ File not found\n")
        continue
    
    try:
        # Load and preprocess image
        img = Image.open(img_path)
        img = img.convert('RGB')
        img_resized = img.resize((224, 224), Image.Resampling.LANCZOS)
        img_array = np.array(img_resized, dtype='float32') / 255.0
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Get raw model output
        raw_output = model.predict(img_batch, verbose=0)
        print(f"Raw logits: {raw_output[0]}")
        
        # Apply softmax
        softmax_output = tf.nn.softmax(raw_output).numpy()
        print(f"After softmax: {softmax_output[0]}")
        
        prob_0 = float(softmax_output[0][0])
        prob_1 = float(softmax_output[0][1])
        
        print(f"  prob[0] = {prob_0:.4f}")
        print(f"  prob[1] = {prob_1:.4f}")
        
        if prob_1 > prob_0:
            print(f"  → Index 1 is higher ({prob_1:.4f} > {prob_0:.4f})")
            if "original" in label.lower() or "real" in label.lower():
                print("  ✓✓✓ IF THIS IS REAL AND INDEX 1 IS HIGHER, THEN: index[1]=REAL, index[0]=FAKE")
                print("       CURRENT CODE ASSUMES: index[0]=REAL, index[1]=FAKE")
                print("       ⚠️  ASSUMPTION IS WRONG - NEED TO SWAP!")
            else:
                print("  ✓✓✓ IF THIS IS FAKE AND INDEX 1 IS HIGHER, THEN: index[1]=FAKE, index[0]=REAL")
                print("       CURRENT CODE ASSUMES: index[0]=REAL, index[1]=FAKE")
                print("       ✓ ASSUMPTION IS CORRECT!")
        else:
            print(f"  → Index 0 is higher ({prob_0:.4f} > {prob_1:.4f})")
            if "original" in label.lower() or "real" in label.lower():
                print("  ✓✓✓ IF THIS IS REAL AND INDEX 0 IS HIGHER, THEN: index[0]=REAL, index[1]=FAKE")
                print("       CURRENT CODE ASSUMES: index[0]=REAL, index[1]=FAKE")
                print("       ✓ ASSUMPTION IS CORRECT!")
            else:
                print("  ✓✓✓ IF THIS IS FAKE AND INDEX 0 IS HIGHER, THEN: index[0]=FAKE, index[1]=REAL")
                print("       CURRENT CODE ASSUMES: index[0]=REAL, index[1]=FAKE")
                print("       ⚠️  ASSUMPTION IS WRONG - NEED TO SWAP!")
        
    except Exception as e:
        print(f"❌ Error: {e}\n")

print("\n" + "=" * 80)
