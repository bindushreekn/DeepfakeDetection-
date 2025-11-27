"""
Test the improved preprocessing and detection with MTCNN + ImageNet normalization.
"""
import os
import json
from features import load_model_from_disk, video_classifier, image_classifier

os.chdir(r'C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main')
load_model_from_disk('./models/deepfake2.keras')

print("=" * 80)
print("TESTING IMPROVED PREPROCESSING WITH MTCNN + ImageNet Normalization")
print("=" * 80)

# Test video
VIDEO_PATH = './test_video.avi'
if os.path.exists(VIDEO_PATH):
    print(f"\nFound test video: {VIDEO_PATH}")
    print("\nClassifying video...")
    res = video_classifier(VIDEO_PATH, sample_interval=5)
    print(f"\nVideo Result:")
    print(f"  Prediction: {res['result']} ({'FAKE' if res['result'] == 1 else 'REAL'})")
    print(f"  Confidence: {res['confidence']:.4f}")
    print(f"  Average fake prob: {res['details'].get('average_fake_prob'):.4f}")
    print(f"  Average real prob: {res['details'].get('average_real_prob'):.4f}")
    print(f"  Frames processed: {res['details'].get('frames_with_faces')}")
else:
    print(f"Video not found: {VIDEO_PATH}")

# Test with FaceForensics examples
print("\n" + "=" * 80)
print("TESTING IMAGE CLASSIFICATION")
print("=" * 80)

test_images = [
    ("LIKELY FAKE (deepfakes)", r"C:\Users\User\Downloads\FaceForensics-master\FaceForensics-master\images\ex_deepfakes.png"),
    ("LIKELY REAL (original)", r"C:\Users\User\Downloads\FaceForensics-master\FaceForensics-master\images\ex_original.png"),
]

for desc, img_path in test_images:
    if not os.path.exists(img_path):
        print(f"\n{desc}: FILE NOT FOUND")
        continue
    
    result = image_classifier(img_path)
    pred_label = "FAKE" if result['result'] == 1 else "REAL"
    
    print(f"\n{desc}")
    print(f"  Predicted: {pred_label}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Fake Prob: {result['details']['fake_probability']:.4f}")
    print(f"  Real Prob: {result['details']['real_probability']:.4f}")

print("\n" + "=" * 80)
print("KEY IMPROVEMENTS APPLIED:")
print("=" * 80)
print("[+] MTCNN face detection (better accuracy than Haarcascade)")
print("[+] ImageNet normalization [(img/255 - mean) / std]")
print("[+] 224x224 input size matching model expectations")
print("[+] Correct softmax index mapping [real_prob, fake_prob]")
print("=" * 80 + "\n")
