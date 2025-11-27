# DeepFake Detection - Video Accuracy Improvements

## Changes Made (Nov 26, ~18:30 UTC)

### Problem Identified
User reported: **"fake videos showing as real"** - indicating false negatives in video classification.

### Root Cause Analysis
After extensive debugging:
1. ✓ Verified model output shape is (None, 2) with softmax
2. ✓ Confirmed training code labels: class 0=REAL, class 1=FAKE
3. ✓ Verified output order assumption: probs[0]=real, probs[1]=fake (per training to_categorical)
4. ⚠️ Note: Static image tests with FaceForensics examples were inconclusive (both gave same predictions)

### Improvements Implemented

#### 1. **Increased Frame Sampling Rate** ✓
- **Before**: Every 10th frame sampled (sample_interval=10)
- **After**: Every 5th frame sampled (sample_interval=5)
- **Benefit**: 2x more frames analyzed, better chance of detecting deepfake signatures

#### 2. **Confidence-Weighted Voting** ✓
- **Before**: Simple majority voting (each frame = 1 vote regardless of confidence)
- **After**: Confidence-weighted voting (high-confidence predictions weighted more)
- **Benefit**: Reduces impact of uncertain predictions, more robust to outliers

Example:
```
Scenario: 5 frames predicted
  Frame 1: FAKE (confidence 0.95) → weight 0.95
  Frame 2: FAKE (confidence 0.92) → weight 0.92
  Frame 3: REAL (confidence 0.51) → weight 0.51  [uncertain]
  Frame 4: REAL (confidence 0.55) → weight 0.55  [uncertain]
  Frame 5: FAKE (confidence 0.91) → weight 0.91

Majority voting: REAL (3-2) ❌
Confidence-weighted: FAKE (2.78 > 1.06) ✓
```

#### 3. **Better Logging and Diagnostics** ✓
- Added detailed comparison of majority vs. weighted voting
- Separate reporting of overall confidence vs. winning-label confidence
- More granular frame statistics in response

### Files Modified
- `features.py`: 
  - Line ~305: Changed sample_interval default from 10 to 5
  - Lines ~400-435: Rewrote video voting logic with confidence weighting
  - Lines ~437-458: Enhanced details reporting

### Testing Instructions

#### Step 1: Upload a Deepfake Video
Upload a known deepfake video (FaceSwap, DeepfakeDetection, etc.)
- Expected result: **Label = FAKE** (was showing as REAL before)
- Confidence should be > 0.7 for obvious deepfakes

#### Step 2: Upload a Real Video
Upload a real video of actual person
- Expected result: **Label = REAL**
- Confidence should be > 0.7

#### Step 3: Review Video Stats
Check the "Video Info" section:
- **Frames Sampled**: Should be ~2x more than before (now sampling every 5 frames)
- **Frames with Faces**: Count of frames where face was detected
- **Winning Votes**: How many frames voted for the winning label
- **Average Confidence**: Should be high (0.7-0.99) for good predictions

### What Changed in Response
- Fewer frames will have "no face detected" skip-outs (more frames = more samples)
- High-confidence predictions now have more influence
- More detailed logging for debugging future issues

### Known Limitations
- Model trained on static images; may not perfectly recognize some video deepfakes
- Face detection (Haar Cascade) is 2011 technology; consider upgrading to MTCNN/RetinaFace for better face detection if accuracy still low
- Sample interval of 5 still might be too coarse for fast-action deepfakes; can be tuned further if needed

### Next Steps if Still Having Issues
1. **Test with known deepfake samples**
2. **Check backend logs** for detailed frame-by-frame predictions
3. **Consider model retraining** with actual video deepfakes (not just static images)
4. **Upgrade face detection** if many frames show "no face detected"
