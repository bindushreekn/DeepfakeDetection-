import os
import json
from features import load_model_from_disk, video_classifier

VIDEO = 'test_video.avi'

os.chdir(r'C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main')
load_model_from_disk('./models/deepfake2.keras')

if not os.path.exists(VIDEO):
    print('Video not found:', VIDEO)
else:
    res = video_classifier(VIDEO, sample_interval=5)
    print(json.dumps(res, indent=2))
