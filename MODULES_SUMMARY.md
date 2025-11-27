# Deepfake Detection - Modules Summary

## Backend Modules (Python)

### Core Framework & API
- **FastAPI** (fastapi) - Web framework for building REST APIs
- **Uvicorn** (uvicorn) - ASGI web server for running FastAPI applications
- **Gunicorn** (gunicorn) - Production-ready WSGI HTTP Server

### Machine Learning & Image Processing
- **TensorFlow/Keras** (tensorflow-cpu) - Deep learning framework for model inference
- **OpenCV** (opencv-python) - Computer vision library for image/video processing and face detection
- **NumPy** (numpy) - Numerical computing and array operations
- **Pillow** (pillow) - Image processing library (included with opencv-python)

### Utilities
- **CORS Middleware** (fastapi.middleware.cors) - Cross-Origin Resource Sharing for frontend-backend communication
- **Base64** (standard library) - Encoding/decoding binary data
- **JSON** (standard library) - Data serialization

## Frontend Modules (JavaScript/React)

### Framework & Build Tools
- **React** (18.2.0) - UI library for building interactive components
- **Vite** (5.4.20) - Modern frontend build tool and dev server
- **Node.js/npm** (10.9.2) - JavaScript runtime and package manager

### UI Components & Styling
- **TailwindCSS** (3.4.3) - Utility-first CSS framework for styling
- **Framer Motion** (12.5.0) - Animation library for smooth transitions
- **React Icons** (various) - Icon libraries including:
  - BsUpload - Upload icon
  - CiVideoOn, CiImageOn - Media icons
  - FaVideo - Video icon (removed with audio cleanup)
- **React-toastify** - Notification/toast messages
- **React-loader-spinner** - Loading spinner component

### Utilities
- **FileReader API** (standard Web API) - For reading uploaded files
- **Fetch API** (standard Web API) - For HTTP requests to backend
- **LocalStorage** (standard Web API) - For persisting user settings
- **Canvas API** (standard Web API) - For extracting video frames

## Model Architecture

### Deepfake Detection Model
- **Model File**: `deepfake2.keras` (Keras format)
- **Input Size**: 224x224 pixels
- **Model Type**: Convolutional Neural Network (CNN)
- **Output**: Binary classification (Real=0, Fake=1)
- **Confidence Output**: 0-1 range (0% = Real, 100% = Fake)

## Key Integration Points

### Backend Inference Pipeline
1. **Image/Video Input** → Uvicorn receives file upload
2. **Face Detection** → Haar Cascade classifier extracts face regions
3. **Preprocessing** → Images resized to 224x224, normalized (0-1)
4. **Model Inference** → TensorFlow runs prediction on cropped face
5. **Confidence Aggregation** → For videos, multiple frames analyzed and result aggregated

### Frontend Visualization
1. **File Upload** → React handles file input
2. **API Call** → Fetch sends to FastAPI backend
3. **Result Display** → Confidence shown as percentage with 2 decimal places
4. **Circular Indicator** → SVG gauge shows percentage visually

## Recent Improvements (v1.1)

### Accuracy Enhancements
- **Face Detection**: Improved `scaleFactor=1.05` (was 1.1) for better detection
- **Minimum Neighbors**: Increased to 7 (was 5) for more reliable face detection
- **Face Margin**: Reduced to 150px (was 200px) for tighter, more relevant crop
- **Frame Sampling**: Video now samples every 2nd frame (was 3rd) for better coverage
- **Confidence Aggregation**: Videos now return average confidence from all analyzed frames

### Confidence Display Fix
- Standardized backend to always return confidence in 0-1 range
- Frontend calculation: `(Math.round(conf * 100 * 100) / 100).toFixed(2)%`
- Ensures exact percentage display with 2 decimal places (e.g., 87.32%)

### Removed Dependencies
- librosa (audio processing)
- soundfile (audio I/O)
- torch (PyTorch - used for RawNet audio model)
- pyyaml (YAML config for audio model)
