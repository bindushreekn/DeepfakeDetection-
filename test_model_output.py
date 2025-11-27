"""
Quick test to verify model output order.
Tests whether model outputs [real_prob, fake_prob] or [fake_prob, real_prob].
"""
import tensorflow as tf
import numpy as np
import os

# Change to correct directory
os.chdir(r"C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main")

# Load model directly
print("Loading model...")
model = tf.keras.models.load_model('./models/deepfake2.keras')
print(f"✓ Model loaded. Output shape: {model.output_shape}")

print("=" * 60)
print("MODEL OUTPUT ORDER TEST")
print("=" * 60)

# Create a dummy input (1, 224, 224, 3)
dummy_input = np.random.rand(1, 224, 224, 3).astype('float32')

# Get raw model output
output = model.predict(dummy_input, verbose=0)
print(f"\nRaw model output shape: {output.shape}")
print(f"Raw model output values: {output}")
print(f"Output[0]: {output[0]}")
print(f"Output[0][0]: {output[0][0]}")
print(f"Output[0][1]: {output[0][1]}")

# Apply softmax to interpret
softmax_output = tf.nn.softmax(output).numpy()
print(f"\nAfter softmax: {softmax_output[0]}")
print(f"Softmax[0][0]: {softmax_output[0][0]:.4f}")
print(f"Softmax[0][1]: {softmax_output[0][1]:.4f}")

# Check which is higher
if softmax_output[0][0] > softmax_output[0][1]:
    print(f"\n✓ Index 0 ({softmax_output[0][0]:.4f}) > Index 1 ({softmax_output[0][1]:.4f})")
    print("  Interpretation: If index 0 is REAL and index 1 is FAKE, then this sample is REAL")
    print("  OR if index 0 is FAKE and index 1 is REAL, then this sample is FAKE")
else:
    print(f"\n✓ Index 1 ({softmax_output[0][1]:.4f}) > Index 0 ({softmax_output[0][0]:.4f})")
    print("  Interpretation: If index 0 is REAL and index 1 is FAKE, then this sample is FAKE")
    print("  OR if index 0 is FAKE and index 1 is REAL, then this sample is REAL")

print("\n" + "=" * 60)
print("NOTE: You need to manually verify one known fake/real sample")
print("to determine if order is correct!")
print("=" * 60)
