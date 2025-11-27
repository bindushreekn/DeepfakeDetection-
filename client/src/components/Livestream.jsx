import { useState, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { 
  FaPlay, 
  FaPause, 
  FaVolumeUp, 
  FaVolumeMute, 
  FaExpand, 
  FaCompress,
  FaVideo,
  FaVideoSlash,
  FaComments,
  FaUser,
  FaHeart,
  FaShare,
  FaCog
} from 'react-icons/fa';
import { BsSend, BsThreeDots } from 'react-icons/bs';
import { IoMdClose } from 'react-icons/io';

const Livestream = ({ isActive, onClose, onStart, onStop, webcamRef, canvasRef, result, liveError, embedded=false }) => {
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [chatMessages, setChatMessages] = useState([
    { id: 1, user: 'Alice', message: 'Great stream!', time: '2:30 PM', isLive: true },
    { id: 2, user: 'Bob', message: 'Amazing quality!', time: '2:31 PM', isLive: true },
    { id: 3, user: 'Charlie', message: 'Keep it up!', time: '2:32 PM', isLive: true },
  ]);
  const [newMessage, setNewMessage] = useState('');
  const [showChat, setShowChat] = useState(true);
  const [viewers, setViewers] = useState(1247);
  const [likes, setLikes] = useState(89);
  const chatContainerRef = useRef(null);
  const videoContainerRef = useRef(null);
  const [fps, setFps] = useState(0);
  const lastFrameTimeRef = useRef(Date.now());

  // Simulate live chat messages
  useEffect(() => {
    if (!isActive) return;

    const interval = setInterval(() => {
      const messages = [
        'Awesome! 🔥',
        'This is incredible!',
        'Keep going!',
        'Love this content!',
        'Amazing work!',
        'So cool!',
        'Perfect!',
        'Great job!',
        'Fantastic!',
        'Brilliant!'
      ];
      
      const users = ['Alex', 'Sam', 'Jordan', 'Casey', 'Riley', 'Taylor', 'Morgan', 'Avery', 'Quinn', 'Sage'];
      
      const randomMessage = messages[Math.floor(Math.random() * messages.length)];
      const randomUser = users[Math.floor(Math.random() * users.length)];
      
      setChatMessages(prev => [...prev, {
        id: Date.now(),
        user: randomUser,
        message: randomMessage,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        isLive: true
      }]);
      
      // Simulate viewer count changes
      setViewers(prev => prev + Math.floor(Math.random() * 3) - 1);
    }, 3000 + Math.random() * 2000);

    return () => clearInterval(interval);
  }, [isActive]);

  // FPS calculation
  useEffect(() => {
    const t = setInterval(() => {
      const now = Date.now();
      const last = lastFrameTimeRef.current;
      const dt = now - last;
      if (dt > 0) setFps(Math.round(1000 / Math.max(1, dt)));
    }, 1000);
    return () => clearInterval(t);
  }, []);

  // Auto-scroll chat to bottom
  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [chatMessages]);

  const handleSendMessage = (e) => {
    e.preventDefault();
    if (!newMessage.trim()) return;

    setChatMessages(prev => [...prev, {
      id: Date.now(),
      user: 'You',
      message: newMessage,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      isLive: true
    }]);
    setNewMessage('');
  };

  const handleLike = () => {
    setLikes(prev => prev + 1);
  };

  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      videoContainerRef.current?.requestFullscreen();
      setIsFullscreen(true);
    } else {
      document.exitFullscreen();
      setIsFullscreen(false);
    }
  };

  const handlePlayPause = () => {
    if (webcamRef.current) {
      if (isPlaying) {
        webcamRef.current.pause();
      } else {
        webcamRef.current.play();
      }
      setIsPlaying(!isPlaying);
    }
  };

  if (!isActive && !embedded) {
    return (
      <motion.div
        initial={{ opacity: 0, scale: 0.9 }}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ opacity: 0, scale: 0.9 }}
        className="fixed inset-0 bg-black/90 backdrop-blur-sm z-50 flex items-center justify-center p-4"
      >
        <div className="bg-gray-900 rounded-2xl p-8 max-w-md w-full text-center">
          <div className="mb-6">
            <FaVideo className="text-6xl text-blue-500 mx-auto mb-4" />
            <h2 className="text-2xl font-bold text-white mb-2">Start Live Stream</h2>
            <p className="text-gray-400">Begin your deepfake detection livestream</p>
          </div>
          
          <div className="space-y-4">
            <button
              onClick={onStart}
              className="w-full bg-red-600 hover:bg-red-700 text-white font-semibold py-3 px-6 rounded-lg transition-colors flex items-center justify-center gap-2"
            >
              <FaVideo className="text-lg" />
              Go Live
            </button>
            
            <button
              onClick={onClose}
              className="w-full bg-gray-700 hover:bg-gray-600 text-white font-semibold py-3 px-6 rounded-lg transition-colors"
            >
              Cancel
            </button>
          </div>
        </div>
      </motion.div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className={`${embedded ? 'relative' : 'fixed inset-0'} bg-black z-50 flex flex-col`}
    >
      {/* Header */}
      <div className="bg-gray-900 border-b border-gray-700 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 bg-red-500 rounded-full animate-pulse"></div>
            <span className="text-red-500 font-semibold">LIVE</span>
          </div>
          <div className="text-white">
            <h1 className="text-xl font-bold">Deepfake Detection Stream</h1>
            <p className="text-sm text-gray-400">{viewers.toLocaleString()} viewers</p>
          </div>
        </div>
        
        <div className="flex items-center gap-4">
          <button
            onClick={() => setShowChat(!showChat)}
            className="text-gray-400 hover:text-white transition-colors p-2"
          >
            <FaComments className="text-xl" />
          </button>
          <button
            onClick={onClose}
            className="text-gray-400 hover:text-white transition-colors p-2"
          >
            <IoMdClose className="text-xl" />
          </button>
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 flex">
        {/* Video Player */}
        <div className="flex-1 relative bg-black" ref={videoContainerRef}>
          <div className="relative w-full h-full flex items-center justify-center">
            {webcamRef.current ? (
              <video
                ref={webcamRef}
                className="w-full h-full object-cover"
                autoPlay
                muted
                playsInline
              />
            ) : (
              <div className="text-center text-white">
                <FaVideoSlash className="text-6xl mx-auto mb-4 text-gray-600" />
                <p className="text-xl">Camera not available</p>
              </div>
            )}

            {/* Video Controls Overlay */}
            <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/80 to-transparent p-6">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <button
                    onClick={handlePlayPause}
                    className="text-white hover:text-gray-300 transition-colors p-2"
                  >
                    {isPlaying ? <FaPause className="text-xl" /> : <FaPlay className="text-xl" />}
                  </button>
                  
                  <button
                    onClick={() => setIsMuted(!isMuted)}
                    className="text-white hover:text-gray-300 transition-colors p-2"
                  >
                    {isMuted ? <FaVolumeMute className="text-xl" /> : <FaVolumeUp className="text-xl" />}
                  </button>
                  
                  <div className="text-white text-sm">
                    {new Date().toLocaleTimeString()}
                  </div>
                </div>

                <div className="flex items-center gap-4">
                  <button
                    onClick={handleLike}
                    className="flex items-center gap-2 text-white hover:text-red-400 transition-colors"
                  >
                    <FaHeart className="text-xl" />
                    <span>{likes}</span>
                  </button>
                  
                  <button className="text-white hover:text-gray-300 transition-colors p-2">
                    <FaShare className="text-xl" />
                  </button>
                  
                  <button
                    onClick={toggleFullscreen}
                    className="text-white hover:text-gray-300 transition-colors p-2"
                  >
                    {isFullscreen ? <FaCompress className="text-xl" /> : <FaExpand className="text-xl" />}
                  </button>
                </div>
              </div>
            </div>

            {/* Prediction Result Overlay */}
            <div className="absolute top-4 left-4 bg-black/60 backdrop-blur-sm rounded-lg p-2 text-white">
              <div className="text-xs text-gray-300">FPS: {fps}</div>
            </div>

            {result && (
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="absolute top-4 right-4 bg-black/80 backdrop-blur-sm rounded-lg p-4 text-white"
              >
                <div className="text-sm text-gray-400 mb-1">AI Prediction</div>
                <div className="text-lg font-bold">
                  {result.result === 0 ? (
                    <span className="text-green-400">✓ Real</span>
                  ) : result.result === 1 ? (
                    <span className="text-red-400">✗ Fake</span>
                  ) : (
                    <span className="text-gray-400">No Face Detected</span>
                  )}
                </div>
                {result.confidence && (
                  <div className="text-sm text-gray-400">
                    Confidence: {Math.round(result.confidence * 100)}%
                  </div>
                )}
                </motion.div>
            )}

            {/* Snapshot and controls (embedded) */}
            <div className="absolute bottom-4 left-4 flex gap-2">
              <button onClick={() => {
                if (!canvasRef.current || !webcamRef.current) return;
                const canvas = canvasRef.current;
                canvas.width = webcamRef.current.videoWidth || 640;
                canvas.height = webcamRef.current.videoHeight || 480;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(webcamRef.current, 0, 0, canvas.width, canvas.height);
                const dataUrl = canvas.toDataURL('image/png');
                const a = document.createElement('a');
                a.href = dataUrl; a.download = 'snapshot.png'; a.click();
              }} className="bg-white/10 text-white px-3 py-2 rounded-lg">Snapshot</button>

              {embedded ? (
                <button onClick={() => { isActive ? onStop() : onStart(); }} className="bg-red-600 text-white px-3 py-2 rounded-lg">{isActive ? 'Stop' : 'Start'}</button>
              ) : null}
            </div>
          </div>
        </div>

        {/* Chat Sidebar */}
        <AnimatePresence>
          {showChat && (
            <motion.div
              initial={{ width: 0, opacity: 0 }}
              animate={{ width: 400, opacity: 1 }}
              exit={{ width: 0, opacity: 0 }}
              className="bg-gray-900 border-l border-gray-700 flex flex-col"
            >
              {/* Chat Header */}
              <div className="p-4 border-b border-gray-700">
                <div className="flex items-center justify-between">
                  <h3 className="text-white font-semibold">Live Chat</h3>
                  <button className="text-gray-400 hover:text-white transition-colors">
                    <BsThreeDots />
                  </button>
                </div>
                <p className="text-sm text-gray-400 mt-1">{chatMessages.length} messages</p>
              </div>

              {/* Chat Messages */}
              <div
                ref={chatContainerRef}
                className="flex-1 overflow-y-auto p-4 space-y-3"
              >
                {chatMessages.map((msg) => (
                  <motion.div
                    key={msg.id}
                    initial={{ opacity: 0, x: 20 }}
                    animate={{ opacity: 1, x: 0 }}
                    className="flex gap-3"
                  >
                    <div className="w-8 h-8 bg-blue-500 rounded-full flex items-center justify-center flex-shrink-0">
                      <FaUser className="text-white text-xs" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 mb-1">
                        <span className="text-white font-medium text-sm">{msg.user}</span>
                        <span className="text-gray-400 text-xs">{msg.time}</span>
                        {msg.isLive && (
                          <span className="text-red-400 text-xs">• LIVE</span>
                        )}
                      </div>
                      <p className="text-gray-300 text-sm break-words">{msg.message}</p>
                    </div>
                  </motion.div>
                ))}
              </div>

              {/* Chat Input */}
              <div className="p-4 border-t border-gray-700">
                <form onSubmit={handleSendMessage} className="flex gap-2">
                  <input
                    type="text"
                    value={newMessage}
                    onChange={(e) => setNewMessage(e.target.value)}
                    placeholder="Type a message..."
                    className="flex-1 bg-gray-800 text-white rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                  <button
                    type="submit"
                    className="bg-blue-600 hover:bg-blue-700 text-white rounded-lg px-3 py-2 transition-colors"
                  >
                    <BsSend className="text-sm" />
                  </button>
                </form>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Error Display */}
      {liveError && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="absolute bottom-4 left-4 right-4 bg-red-600/90 backdrop-blur-sm rounded-lg p-4 text-white"
        >
          <div className="flex items-center gap-2 mb-2">
            <FaVideoSlash className="text-lg" />
            <span className="font-semibold">Camera Error</span>
          </div>
          <p className="text-sm">{liveError}</p>
        </motion.div>
      )}

      {/* Hidden canvas for frame capture */}
      <canvas ref={canvasRef} style={{ display: 'none' }} />
    </motion.div>
  );
};

export default Livestream;
