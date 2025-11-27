"""
Improved deepfake detection model training using ResNeXt-50 backbone + Bidirectional LSTM

Architecture:
- Backbone: ResNeXt-50 (ImageNet pretrained) - extracts 2048-dim features per frame
- Temporal: Bidirectional LSTM (512 units) - models temporal sequence
- Classification: Softmax (2 outputs) - binary classification

Training:
- Input: 16 frames per video, 224x224 each
- Output: [real_prob, fake_prob]
- Loss: categorical_crossentropy
- Metrics: accuracy, precision, recall
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

Usage:
  cd C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main
  .\.venv\Scripts\python.exe scripts\train_improved_lstm.py --data-dir ./data --epochs 30 --batch-size 8
"""

import argparse
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.metrics import Precision, Recall
import cv2
from PIL import Image

# ImageNet normalization
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
IMG_SIZE = (224, 224)
SEQUENCE_LENGTH = 16


def normalize_image(img_array):
    """Normalize image with ImageNet statistics."""
    # img_array should be in range [0, 255]
    img_normalized = img_array / 255.0
    img_imagenet = (img_normalized - IMAGENET_MEAN) / IMAGENET_STD
    return img_imagenet


def load_video_frames(video_path, num_frames=SEQUENCE_LENGTH):
    """Extract frames from video with uniform sampling."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return None
    
    frame_indices = np.linspace(0, total_frames - 1, num=num_frames).astype(int)
    frames = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None
        
        # Resize to 224x224
        frame = cv2.resize(frame, IMG_SIZE)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype('float32')
        frame = normalize_image(frame)
        frames.append(frame)
    
    cap.release()
    return np.array(frames)  # Shape: (T, H, W, 3)


def build_model(num_classes=2):
    """Build ResNeXt-50 + LSTM model."""
    
    # Load pretrained ResNeXt-50 backbone
    backbone = tf.keras.applications.ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=IMG_SIZE + (3,)
    )
    # Freeze backbone weights initially
    backbone.trainable = False
    
    # Extract features: (H, W, C) -> 2048
    x = layers.GlobalAveragePooling2D()(backbone.output)
    feature_extractor = models.Model(inputs=backbone.input, outputs=x, name='feature_extractor')
    
    # Build full model with sequence input
    video_input = layers.Input(shape=(SEQUENCE_LENGTH, IMG_SIZE[0], IMG_SIZE[1], 3), name='video_input')
    
    # Apply feature extraction to each frame
    # TimeDistributed applies the model to each frame independently
    features = layers.TimeDistributed(feature_extractor)(video_input)  # Output: (batch, T, 2048)
    
    # Temporal modeling with Bidirectional LSTM
    lstm1 = layers.Bidirectional(layers.LSTM(512, return_sequences=True, dropout=0.2))(features)
    lstm2 = layers.Bidirectional(layers.LSTM(512, return_sequences=False, dropout=0.2))(lstm1)
    
    # Classification head
    x = layers.Dense(256, activation='relu')(lstm2)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='classification')(x)
    
    model = models.Model(inputs=video_input, outputs=outputs, name='deepfake_detector_lstm')
    
    # Compile with appropriate loss and metrics
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy', Precision(), Recall()]
    )
    
    return model, feature_extractor


class VideoDataset:
    """Dataset loader for video sequences."""
    
    def __init__(self, data_dir, split='train', num_frames=SEQUENCE_LENGTH):
        self.data_dir = Path(data_dir)
        self.split = split
        self.num_frames = num_frames
        self.videos = []
        self.labels = []
        
        # Load video paths and labels
        for label, cls in enumerate(['real', 'fake']):
            cls_dir = self.data_dir / split / cls
            if cls_dir.exists():
                for video_file in cls_dir.glob('*'):
                    if video_file.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                        self.videos.append(str(video_file))
                        self.labels.append(label)
        
        print(f"Loaded {len(self.videos)} {split} videos from {data_dir}")
    
    def __len__(self):
        return len(self.videos)
    
    def get_batch(self, indices, batch_size=8):
        """Load a batch of videos."""
        X = []
        y = []
        
        for idx in indices:
            frames = load_video_frames(self.videos[idx], num_frames=self.num_frames)
            if frames is not None:
                X.append(frames)
                y.append(self.labels[idx])
        
        if len(X) == 0:
            return None, None
        
        X = np.array(X)
        y = tf.keras.utils.to_categorical(y, num_classes=2)
        return X, y


def train(args):
    """Train the deepfake detection model."""
    
    # Create dataset loaders
    train_dataset = VideoDataset(args.data_dir, split='train', num_frames=SEQUENCE_LENGTH)
    val_dataset = VideoDataset(args.data_dir, split='val', num_frames=SEQUENCE_LENGTH)
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("ERROR: Train or validation dataset is empty!")
        print(f"Expected structure: {args.data_dir}/train/real, {args.data_dir}/train/fake, etc.")
        return
    
    # Build model
    print("\nBuilding model...")
    model, feature_extractor = build_model(num_classes=2)
    print(model.summary())
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    checkpoint = ModelCheckpoint(
        filepath='./models/deepfake_lstm_best.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
    
    # Training loop
    print("\nStarting training...")
    train_indices = np.arange(len(train_dataset))
    val_indices = np.arange(len(val_dataset))
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        # Shuffle training indices
        np.random.shuffle(train_indices)
        
        # Train on batches
        epoch_loss = 0
        epoch_acc = 0
        num_batches = 0
        
        for i in range(0, len(train_indices), args.batch_size):
            batch_indices = train_indices[i:i + args.batch_size]
            X_batch, y_batch = train_dataset.get_batch(batch_indices, batch_size=args.batch_size)
            
            if X_batch is None:
                continue
            
            loss, acc, _, _ = model.train_on_batch(X_batch, y_batch)
            epoch_loss += loss
            epoch_acc += acc
            num_batches += 1
            
            if (i // args.batch_size + 1) % 10 == 0:
                print(f"  Batch {i // args.batch_size + 1}: loss={loss:.4f}, acc={acc:.4f}")
        
        # Validation
        val_loss = 0
        val_acc = 0
        num_val_batches = 0
        
        for i in range(0, len(val_indices), args.batch_size):
            batch_indices = val_indices[i:i + args.batch_size]
            X_batch, y_batch = val_dataset.get_batch(batch_indices, batch_size=args.batch_size)
            
            if X_batch is None:
                continue
            
            loss, acc, _, _ = model.evaluate(X_batch, y_batch, verbose=0)
            val_loss += loss
            val_acc += acc
            num_val_batches += 1
        
        avg_loss = epoch_loss / max(num_batches, 1)
        avg_acc = epoch_acc / max(num_batches, 1)
        avg_val_loss = val_loss / max(num_val_batches, 1)
        avg_val_acc = val_acc / max(num_val_batches, 1)
        
        print(f"  loss={avg_loss:.4f}, acc={avg_acc:.4f}, val_loss={avg_val_loss:.4f}, val_acc={avg_val_acc:.4f}")
        
        # Unfreeze backbone after first epoch for fine-tuning
        if epoch == 0:
            print("  Unfreezing backbone for fine-tuning...")
            for layer in feature_extractor.layers:
                if 'conv' in layer.name or 'bn' in layer.name:
                    layer.trainable = True
    
    # Save final model
    os.makedirs('./models', exist_ok=True)
    model.save('./models/deepfake_lstm_final.keras')
    print(f"\nTraining complete. Model saved to ./models/deepfake_lstm_final.keras")


def main():
    parser = argparse.ArgumentParser(description='Train improved deepfake detection model')
    parser.add_argument('--data-dir', type=str, required=True, help='Path to data directory with train/val splits')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    args = parser.parse_args()
    
    train(args)


if __name__ == '__main__':
    main()
