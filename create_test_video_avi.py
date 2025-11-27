import cv2
import numpy as np

output_path = 'test_video.avi'
fps = 20
frame_size = (320, 240)
duration_seconds = 2
frames = fps * duration_seconds

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_path, fourcc, fps, frame_size)

for i in range(frames):
    frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    # draw moving rectangle
    x = int((i / frames) * (frame_size[0] - 60))
    cv2.rectangle(frame, (x, 50), (x+60, 110), (0, 255, 0), -1)
    cv2.putText(frame, f'Frame {i}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    out.write(frame)

out.release()
print('Created video:', output_path)
