import os
import json
from features import load_model_from_disk, video_classifier

VIDEO = r"C:\Users\User\Desktop\DeepFakeDetection\Fake1.mp4"

os.chdir(r'C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main')
load_model_from_disk('./models/deepfake2.keras')

if not os.path.exists(VIDEO):
    print('Video not found:', VIDEO)
else:
    res = video_classifier(VIDEO, sample_interval=5)
    print("RESULT:", res['result'], "('FAKE' if 1 else 'REAL')")
    print("Confidence:", res['confidence'])
    print("Average fake prob:", res['details'].get('average_fake_prob'))
    print("Average real prob:", res['details'].get('average_real_prob'))
    print("\nFull response:")
    print(json.dumps(res, indent=2))
