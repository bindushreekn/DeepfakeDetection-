import os
import json
from features import load_model_from_disk, video_classifier

os.chdir(r'C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main')
load_model_from_disk('./models/deepfake2.keras')

video_path = 'test_video.mp4'
if not os.path.exists(video_path):
    print('Test video not found:', video_path)
else:
    res = video_classifier(video_path, sample_interval=5)
    print(json.dumps(res, indent=2))
