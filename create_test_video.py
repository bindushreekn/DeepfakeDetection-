import cv2
import numpy as np

# Create a simple test video
output_path = "test_video.mp4"
fps = 30
duration = 2  # seconds
frame_size = (640, 480)

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, frame_size)

# Generate 60 frames (2 seconds at 30fps)
for i in range(60):
    # Create synthetic content
    frame = np.random.randint(50, 150, (*frame_size, 3), dtype=np.uint8)
    cv2.putText(frame, f'Frame {i}', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    out.write(frame)

out.release()
print(f"Test video created: {output_path}")
