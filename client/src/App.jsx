import { useState, useEffect } from "react";
import { ToastContainer, toast } from "react-toastify";
import "react-toastify/dist/ReactToastify.css";
import { CiImageOn, CiVideoOn } from "react-icons/ci";
import { FiLogOut } from "react-icons/fi";
import { DNA } from "react-loader-spinner";
import { motion } from "framer-motion";
import "./App.css";

const App = () => {
  const BASEURL = "http://localhost:8000";

  const [mediaUrl, setMediaUrl] = useState("");
  const [mediaType, setMediaType] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);

  // Check model status on mount
  useEffect(() => {
    const checkModel = async () => {
      try {
        const res = await fetch(`${BASEURL}/`);
        const data = await res.json();
        setModelLoaded(data.model_loaded ?? false);
      } catch (e) {
        console.warn("Could not check model status:", e);
        setModelLoaded(false);
      }
    };
    checkModel();
    const interval = setInterval(checkModel, 5000);
    return () => clearInterval(interval);
  }, []);

  const handleUpload = (e, type) => {
    const file = e.target.files[0];
    if (!file) return;

    setSelectedFile(file);
    setMediaType(type);
    setResult(null);

    const reader = new FileReader();
    reader.onloadend = () => {
      setMediaUrl(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      toast.error("No file selected");
      return;
    }
    if (!modelLoaded) {
      toast.error("Model not loaded");
      return;
    }

    try {
      setLoading(true);
      const formData = new FormData();
      formData.append(mediaType, selectedFile);
      const endpoint =
        mediaType === "video" ? "predictVideo" : "predictImage";

      const res = await fetch(`${BASEURL}/${endpoint}`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (res.ok) {
        setResult(data);
        toast.success("Prediction complete");
      } else {
        toast.error(data.error || "Prediction failed");
      }
    } catch (error) {
      toast.error("API Error: " + error.message);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setMediaUrl("");
    setMediaType(null);
    setSelectedFile(null);
    setResult(null);
  };

  const handleLogout = () => {
    handleReset();
    toast.info("Ready for new analysis");
  };

  // Determine display label and color based on prediction result
  let displayLabel = "—";
  let displayColor = "text-gray-400";
  let confidencePercent = null;
  let isLowConfidence = false;

  if (result) {
    if (result.result === 0) {
      displayLabel = "REAL";
      displayColor = "text-green-400";
    } else if (result.result === 1) {
      displayLabel = "FAKE";
      displayColor = "text-red-400";
    } else {
      displayLabel = "NO FACE";
      displayColor = "text-yellow-400";
    }

    if (result.confidence !== null && !isNaN(result.confidence)) {
      confidencePercent = Math.round(result.confidence * 100 * 100) / 100;
      isLowConfidence =
        result.details?.low_confidence ?? confidencePercent < 40;
    }
  }

  const extractedFrames = result?.details?.extracted_frames || [];
  const framePredictions = result?.details?.frame_predictions || [];

  return (
    <div className="app-container">
      <div className="animated-bg">
        <div className="blob blob-1"></div>
        <div className="blob blob-2"></div>
        <div className="blob blob-3"></div>
      </div>

      <nav className="navbar">
        <div className="navbar-content">
          <h1 className="navbar-title">🔍 Deepfake Detection</h1>
          <div className="navbar-actions">
            {mediaUrl && (
              <button
                onClick={handleLogout}
                className="btn btn-icon"
                title="Start Over"
              >
                <FiLogOut size={20} />
              </button>
            )}
          </div>
        </div>
      </nav>

      <div className="main-content">
        {!mediaUrl ? (
          <motion.div
            className="upload-section"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <h2 className="upload-title">Upload File for Analysis</h2>
            <div className="upload-cards">
              <label className="upload-card">
                <div className="card-content">
                  <CiImageOn size={60} />
                  <span className="card-label">Upload Image</span>
                </div>
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => handleUpload(e, "image")}
                  className="hidden"
                />
              </label>

              <label className="upload-card">
                <div className="card-content">
                  <CiVideoOn size={60} />
                  <span className="card-label">Upload Video</span>
                </div>
                <input
                  type="file"
                  accept="video/*"
                  onChange={(e) => handleUpload(e, "video")}
                  className="hidden"
                />
              </label>
            </div>
          </motion.div>
        ) : (
          <div className="split-container">
            {/* LEFT: Media Section */}
            <motion.div
              className="media-section"
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
            >
              <div className="media-card">
                {mediaType === "video" ? (
                  <video src={mediaUrl} controls className="media-preview" />
                ) : (
                  <img src={mediaUrl} alt="Uploaded" className="media-preview" />
                )}
              </div>
              {!loading && !result && (
                <motion.button
                  onClick={handlePredict}
                  className="btn btn-primary"
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                >
                  Analyze
                </motion.button>
              )}
            </motion.div>

            {/* RIGHT: Results + Frames Section */}
            <motion.div
              className="result-section"
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
            >
              {loading ? (
                <div className="loading-container">
                  <DNA
                    visible={true}
                    height="80"
                    width="80"
                    ariaLabel="dna-loading"
                    wrapperClass="dna-wrapper"
                  />
                  <p className="loading-text">Analyzing...</p>
                </div>
              ) : result ? (
                <div className="result-content">
                  {/* Prediction Result Card */}
                  <motion.div
                    className="result-card"
                    initial={{ scale: 0.9, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                  >
                    <div className={`result-label ${displayColor}`}>
                      {displayLabel}
                    </div>

                    {confidencePercent !== null && (
                      <div className="confidence-section">
                        <svg className="confidence-gauge" viewBox="0 0 120 120">
                          <defs>
                            <linearGradient id="gaugeGradient">
                              <stop offset="0%" stopColor="#7C3AED" />
                              <stop offset="100%" stopColor="#06B6D4" />
                            </linearGradient>
                          </defs>
                          <circle
                            cx="60"
                            cy="60"
                            r="50"
                            fill="none"
                            stroke="#2d3748"
                            strokeWidth="8"
                          />
                          <circle
                            cx="60"
                            cy="60"
                            r="50"
                            fill="none"
                            stroke="url(#gaugeGradient)"
                            strokeWidth="8"
                            strokeDasharray={`${(confidencePercent / 100) * 314} 314`}
                            strokeLinecap="round"
                            transform="rotate(-90 60 60)"
                          />
                          <text
                            x="60"
                            y="70"
                            textAnchor="middle"
                            className="gauge-text"
                          >
                            {confidencePercent.toFixed(2)}%
                          </text>
                        </svg>
                        {isLowConfidence && (
                          <div className="low-confidence-warning">
                            ⚠️ Low Confidence ({confidencePercent.toFixed(2)}%)
                          </div>
                        )}
                      </div>
                    )}



                    {/* Video Stats */}
                    {mediaType === "video" && result.details && (
                      <div className="video-stats">
                        <p>
                          <span className="stat-label">Frames Sampled:</span>{" "}
                          {result.details.frames_sampled}
                        </p>
                        <p>
                          <span className="stat-label">Faces Detected:</span>{" "}
                          {result.details.frames_with_faces}
                        </p>
                        <p>
                          <span className="stat-label">Winning Votes:</span>{" "}
                          {result.details.winning_votes} /{" "}
                          {result.details.frames_with_faces}
                        </p>
                      </div>
                    )}

                    <div className="result-actions">
                      <motion.button
                        onClick={handleReset}
                        className="btn btn-secondary"
                        whileHover={{ scale: 1.05 }}
                      >
                        Try Another
                      </motion.button>
                    </div>
                  </motion.div>

                  {/* Extracted Frames Gallery (for videos) - Horizontal Strip */}
                  {mediaType === "video" && extractedFrames.length > 0 && (
                    <motion.div
                      className="frames-gallery"
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: 0.3 }}
                    >
                      <h3 className="frames-title">
                        Extracted Frames ({extractedFrames.length})
                      </h3>
                      <div className="frames-container">
                        {extractedFrames.map((frame, idx) => (
                          <img
                            key={idx}
                            src={frame.data}
                            alt={`Frame ${frame.frame_index}`}
                            className="frame-thumb"
                          />
                        ))}
                      </div>
                    </motion.div>
                  )}
                </div>
              ) : (
                <div className="placeholder-text">
                  Click "Analyze" to get results
                </div>
              )}
            </motion.div>
          </div>
        )}
      </div>

      <ToastContainer position="top-right" autoClose={3000} />
    </div>
  );
};

export default App;