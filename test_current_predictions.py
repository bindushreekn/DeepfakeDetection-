"""
Direct test of what the current features.py predicts on test images.
"""
import os
from PIL import Image
from features import image_classifier

os.chdir(r"C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main")

test_images = [
    ("LIKELY DEEPFAKE", r"C:\Users\User\Downloads\FaceForensics-master\FaceForensics-master\images\ex_deepfakes.png"),
    ("LIKELY REAL", r"C:\Users\User\Downloads\FaceForensics-master\FaceForensics-master\images\ex_original.png"),
]

print("=" * 80)
print("CURRENT PREDICTION LOGIC TEST")
print("=" * 80)

for desc, img_path in test_images:
    if not os.path.exists(img_path):
        print(f"\n{desc}: FILE NOT FOUND\n")
        continue
    
    print(f"\n{desc}")
    print(f"Image: {img_path}")
    
    result = image_classifier(img_path)
    
    if result:
        print(f"  Result: {result['result']} ({'FAKE' if result['result'] == 1 else 'REAL'})")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  Fake Prob: {result['details']['fake_probability']:.4f}")
        print(f"  Real Prob: {result['details']['real_probability']:.4f}")
    else:
        print("  ERROR: Could not classify")

print("\n" + "=" * 80)
print("ANALYSIS:")
print("=" * 80)
print("If FAKE image was predicted as REAL (result=0), then output order is REVERSED")
print("If FAKE image was predicted as FAKE (result=1), then output order is CORRECT")
