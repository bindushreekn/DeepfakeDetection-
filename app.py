from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging
import os

import features

# Setup logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)

app = FastAPI(title="Deepfake Detection API", version="2.0")


@app.on_event("startup")
def startup_event():
    """Load model at startup and log status."""
    logger.info("=== STARTING DEEPFAKE DETECTION API ===")
    features.load_model_from_disk()
    if features.model_loaded:
        logger.info("✓ Model loaded successfully")
    else:
        logger.warning("✗ Model failed to load")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get('/')
def home():
    """Root endpoint."""
    return JSONResponse(content={'status': 'API is running', 'model_loaded': features.model_loaded})


@app.post("/predictVideo")
async def predict_video(video: UploadFile = File(...)):
    """Predict deepfake in uploaded video."""
    video_path = "temp_video.mp4"
    try:
        # Save uploaded file
        content = await video.read()
        with open(video_path, "wb") as f:
            f.write(content)
        logger.info(f"Video received: {len(content)} bytes")

        # Predict
        if not features.model_loaded:
            raise HTTPException(status_code=503, detail='Model not loaded')

        prediction = features.video_classifier(video_path)
        logger.info(f"Video prediction result: {prediction}")
        return JSONResponse(content=prediction, status_code=200)
    
    except Exception as e:
        logger.exception(f"Error in predict_video: {e}")
        return JSONResponse(
            status_code=400,
            content={"error": "video_processing_failed", "details": str(e)}
        )
    finally:
        # Cleanup temp file
        if os.path.exists(video_path):
            try:
                os.remove(video_path)
            except:
                pass




@app.post("/predictImage")
async def predict_image(image: UploadFile = File(...)):
    """Predict deepfake in uploaded image."""
    image_path = 'temp_image.jpg'
    try:
        # Save uploaded file
        content = await image.read()
        with open(image_path, "wb") as f:
            f.write(content)
        logger.info(f"Image received: {len(content)} bytes")

        # Predict
        if not features.model_loaded:
            raise HTTPException(status_code=503, detail='Model not loaded')
        
        prediction = features.image_classifier(image_path)
        logger.info(f"Image prediction result: {prediction}")
        return JSONResponse(content=prediction, status_code=200)

    except Exception as e:
        logger.exception(f"Error in predict_image: {e}")
        return JSONResponse(
            status_code=400,
            content={"error": "image_processing_failed", "details": str(e)}
        )
    finally:
        # Cleanup temp file
        if os.path.exists(image_path):
            try:
                os.remove(image_path)
            except:
                pass


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)