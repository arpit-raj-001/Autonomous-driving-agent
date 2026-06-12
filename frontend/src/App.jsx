import React, { useState, useRef, useEffect } from 'react';
import './App.css';

const CLASS_COLORS = {
  "Background/Road": "#1a1a1a",
  "Lane Markings": "#9dea32",
  "Vegetation": "#6b8e23",
  "Vehicles": "#00008e",
  "Sidewalks": "#f423e8"
};

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [fileType, setFileType] = useState('');
  const [previewUrl, setPreviewUrl] = useState('');
  const [processedData, setProcessedData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [sliderPosition, setSliderPosition] = useState(50);
  const [viewMode, setViewMode] = useState('slider'); // 'slider', 'overlay', 'sideBySide'
  const fileInputRef = useRef(null);

  // States and refs for synchronized video player
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isMuted, setIsMuted] = useState(false);
  const [videoProgress, setVideoProgress] = useState(null);

  // Checkbox class selection state
  const [selectedClasses, setSelectedClasses] = useState(['1', '2', '3', '4']);

  const originalVideoRef = useRef(null);
  const processedVideoRef = useRef(null);

  const toggleClass = (classId) => {
    if (classId === 'all') {
      if (selectedClasses.length === 4) {
        setSelectedClasses([]);
      } else {
        setSelectedClasses(['1', '2', '3', '4']);
      }
    } else {
      if (selectedClasses.includes(classId)) {
        setSelectedClasses(selectedClasses.filter(c => c !== classId));
      } else {
        setSelectedClasses([...selectedClasses, classId]);
      }
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      const type = file.type.startsWith('video/') ? 'video' : 'image';
      setFileType(type);
      setPreviewUrl(URL.createObjectURL(file));
      setProcessedData(null);
      setIsPlaying(false);
      setCurrentTime(0);
      setDuration(0);
    }
  };

  const handlePlayPause = () => {
    const nextPlaying = !isPlaying;
    setIsPlaying(nextPlaying);
    if (nextPlaying) {
      originalVideoRef.current?.play().catch(() => {});
      processedVideoRef.current?.play().catch(() => {});
    } else {
      originalVideoRef.current?.pause();
      processedVideoRef.current?.pause();
    }
  };

  const handleScrub = (e) => {
    const newTime = parseFloat(e.target.value);
    setCurrentTime(newTime);
    if (originalVideoRef.current) originalVideoRef.current.currentTime = newTime;
    if (processedVideoRef.current) processedVideoRef.current.currentTime = newTime;
  };

  const handleTimeUpdate = (e) => {
    setCurrentTime(e.target.currentTime);
  };

  const handleLoadedMetadata = (e) => {
    setDuration(e.target.duration);
  };

  const handleMuteToggle = () => {
    const nextMuted = !isMuted;
    setIsMuted(nextMuted);
  };

  const formatTime = (timeInSeconds) => {
    if (isNaN(timeInSeconds)) return "0:00";
    const minutes = Math.floor(timeInSeconds / 60);
    const seconds = Math.floor(timeInSeconds % 60);
    return `${minutes}:${seconds < 10 ? '0' : ''}${seconds}`;
  };

  // Keep videos synchronized when viewMode changes
  useEffect(() => {
    if (fileType === 'video' && processedData) {
      const timer = setTimeout(() => {
        if (processedVideoRef.current) {
          processedVideoRef.current.currentTime = currentTime;
          processedVideoRef.current.muted = isMuted;
          if (isPlaying) {
            processedVideoRef.current.play().catch(() => {});
          } else {
            processedVideoRef.current.pause();
          }
        }
        if (originalVideoRef.current) {
          originalVideoRef.current.currentTime = currentTime;
          originalVideoRef.current.muted = true; // original is always muted
          if (isPlaying) {
            originalVideoRef.current.play().catch(() => {});
          } else {
            originalVideoRef.current.pause();
          }
        }
      }, 100);
      return () => clearTimeout(timer);
    }
  }, [viewMode, processedData, fileType]);

  const uploadAndProcess = async () => {
    if (!selectedFile) return;
    setLoading(true);
    const formData = new FormData();
    formData.append('file', selectedFile);

    const taskId = fileType === 'video' ? `task_${Date.now()}_${Math.random().toString(36).substring(2, 9)}` : null;
    
    // Build target classes query parameters
    const params = new URLSearchParams();
    if (taskId) params.append('task_id', taskId);
    
    const classesToDraw = selectedClasses.length === 0 ? ['1', '2', '3', '4'] : selectedClasses;
    params.append('classes', classesToDraw.join(','));
    
    // Lower lane threshold to 15% if ONLY Lane Markings are selected
    if (classesToDraw.length === 1 && classesToDraw[0] === '1') {
      params.append('lane_threshold', '0.15');
    }
    
    const queryString = params.toString() ? `?${params.toString()}` : '';
    const endpoint = fileType === 'image' ? `/predict-image${queryString}` : `/predict-video${queryString}`;
    
    let pollInterval = null;
    if (taskId) {
      setVideoProgress({ progress: 0, processed_frames: 0, total_frames: 0 });
      pollInterval = setInterval(async () => {
        try {
          const res = await fetch(`http://127.0.0.1:8000/video-progress/${taskId}`);
          if (res.ok) {
            const data = await res.json();
            setVideoProgress(data);
          }
        } catch (err) {
          console.error("Progress poll failed:", err);
        }
      }, 1000);
    }

    try {
      const response = await fetch(`http://127.0.0.1:8000${endpoint}`, {
        method: 'POST',
        body: formData,
      });
      
      if (!response.ok) throw new Error("Processing failed.");

      if (fileType === 'image') {
        const data = await response.json();
        setProcessedData(data);
      } else {
        const blob = await response.blob();
        const videoUrl = URL.createObjectURL(blob);
        setProcessedData({ videoUrl });
      }
    } catch (err) {
      alert("Error processing media: " + err.message);
    } finally {
      if (pollInterval) clearInterval(pollInterval);
      setVideoProgress(null);
      setLoading(false);
    }
  };

  const handleSliderMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const percentage = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setSliderPosition(percentage);
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <div className="logo-glow"></div>
        <h1>CARLA Semantic Vision</h1>
        <p>Real-time segmentation pipeline for autonomous vehicle navigation</p>
      </header>

      <main className="main-content">
        {/* Left Control Panel */}
        <section className="control-panel glass-card">
          <h2>Upload Input Media</h2>
          <div 
            className="drop-zone"
            onClick={() => fileInputRef.current.click()}
          >
            <p>Drag & Drop or Click to browse</p>
            <span>Supports JPG, PNG, MP4</span>
            <input 
              type="file" 
              ref={fileInputRef} 
              style={{ display: 'none' }} 
              accept="image/*,video/*"
              onChange={handleFileChange}
            />
          </div>

          {/* Target Features Selection Checkboxes */}
          <div className="filter-section">
            <h3>Target Features to Segment</h3>
            <div className="checkbox-grid">
              <label className="checkbox-item">
                <input 
                  type="checkbox" 
                  checked={selectedClasses.length === 4}
                  onChange={() => toggleClass('all')}
                />
                <span className="checkbox-custom"></span>
                <span className="checkbox-label">All Features (Default)</span>
              </label>

              <label className="checkbox-item">
                <input 
                  type="checkbox" 
                  checked={selectedClasses.includes('1')}
                  onChange={() => toggleClass('1')}
                />
                <span className="checkbox-custom color-dot" style={{ '--dot-color': '#9dea32' }}></span>
                <span className="checkbox-label">Lane Markings</span>
              </label>

              <label className="checkbox-item">
                <input 
                  type="checkbox" 
                  checked={selectedClasses.includes('3')}
                  onChange={() => toggleClass('3')}
                />
                <span className="checkbox-custom color-dot" style={{ '--dot-color': '#00008e' }}></span>
                <span className="checkbox-label">Vehicles</span>
              </label>

              <label className="checkbox-item">
                <input 
                  type="checkbox" 
                  checked={selectedClasses.includes('2')}
                  onChange={() => toggleClass('2')}
                />
                <span className="checkbox-custom color-dot" style={{ '--dot-color': '#6b8e23' }}></span>
                <span className="checkbox-label">Vegetation</span>
              </label>

              <label className="checkbox-item">
                <input 
                  type="checkbox" 
                  checked={selectedClasses.includes('4')}
                  onChange={() => toggleClass('4')}
                />
                <span className="checkbox-custom color-dot" style={{ '--dot-color': '#f423e8' }}></span>
                <span className="checkbox-label">Sidewalks</span>
              </label>
            </div>
          </div>

          {selectedFile && (
            <div className="file-info">
              <p>Selected: <strong>{selectedFile.name}</strong></p>
              <button className="btn btn-primary" onClick={uploadAndProcess} disabled={loading}>
                {loading ? "Processing..." : "Run AI Inference"}
              </button>
            </div>
          )}

          {/* Color Code Legend */}
          <div className="legend-section">
            <h3>Detection Legend</h3>
            <div className="legend-grid">
              {Object.entries(CLASS_COLORS).map(([name, color]) => (
                <div key={name} className="legend-item">
                  <span className="color-box" style={{ backgroundColor: color }}></span>
                  <span>{name}</span>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Right Output Viewer */}
        <section className="viewer-panel glass-card">
          <div className="viewer-header">
            <h2>Segmentation Output</h2>
            {processedData && (
              <div className="view-mode-tabs">
                <button className={`tab ${viewMode==='slider'?'active':''}`} onClick={()=>setViewMode('slider')}>Slider</button>
                <button className={`tab ${viewMode==='overlay'?'active':''}`} onClick={()=>setViewMode('overlay')}>Overlay</button>
                <button className={`tab ${viewMode==='sideBySide'?'active':''}`} onClick={()=>setViewMode('sideBySide')}>Side-by-Side</button>
              </div>
            )}
          </div>

          <div className="media-container">
            {loading && (
              <div className="loader-container">
                <div className="spinner"></div>
                <p>Running segmentation model on CPU...</p>
                {fileType === 'video' && videoProgress && (
                  <div className="video-processing-progress">
                    <div className="progress-bar-container">
                      <div 
                        className="progress-bar-fill" 
                        style={{ width: `${videoProgress.progress}%` }}
                      >
                        <div className="progress-bar-glow"></div>
                      </div>
                    </div>
                    <div className="progress-bar-text">
                      <span>Processing: {videoProgress.progress}%</span>
                      {videoProgress.total_frames > 0 && (
                        <span>({videoProgress.processed_frames} / {videoProgress.total_frames} frames)</span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {!loading && !processedData && previewUrl && (
              <div className="preview-box">
                {fileType === 'image' ? (
                  <img src={previewUrl} alt="Original input preview" className="full-media" />
                ) : (
                  <video src={previewUrl} controls className="full-media" />
                )}
              </div>
            )}

            {!loading && !processedData && !previewUrl && (
              <div className="empty-state">
                <p>No media uploaded. Select a file from the control panel to see predictions.</p>
              </div>
            )}

            {/* Render Processed Output */}
            {!loading && processedData && (
              <div className="output-viewport">
                {fileType === 'image' ? (
                  <>
                    {viewMode === 'slider' && (
                      <div className="slider-wrapper" onMouseMove={handleSliderMove}>
                        <img src={processedData.original_image} alt="Original" className="slider-img" />
                        <div className="overlay-wrapper" style={{ clipPath: `polygon(0 0, ${sliderPosition}% 0, ${sliderPosition}% 100%, 0 100%)` }}>
                          <img src={processedData.overlay_image} alt="Segmented" className="slider-img" />
                        </div>
                        <div className="slider-line" style={{ left: `${sliderPosition}%` }}>
                          <div className="slider-handle"></div>
                        </div>
                      </div>
                    )}

                    {viewMode === 'overlay' && (
                      <img src={processedData.overlay_image} alt="Overlay mask" className="full-media" />
                    )}

                    {viewMode === 'sideBySide' && (
                      <div className="side-by-side-grid">
                        <div className="grid-item">
                          <span>Original</span>
                          <img src={processedData.original_image} alt="Original" />
                        </div>
                        <div className="grid-item">
                          <span>Segmentation Mask</span>
                          <img src={processedData.mask_image} alt="Mask" />
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="video-viewport-wrapper">
                    {viewMode === 'slider' && (
                      <div className="slider-wrapper" onMouseMove={handleSliderMove}>
                        <video 
                          ref={originalVideoRef}
                          src={previewUrl}
                          muted
                          loop
                          playsInline
                          className="slider-img"
                        />
                        <div className="overlay-wrapper" style={{ clipPath: `polygon(0 0, ${sliderPosition}% 0, ${sliderPosition}% 100%, 0 100%)` }}>
                          <video 
                            ref={processedVideoRef}
                            src={processedData.videoUrl}
                            muted={isMuted}
                            loop
                            playsInline
                            onTimeUpdate={handleTimeUpdate}
                            onLoadedMetadata={handleLoadedMetadata}
                            className="slider-img"
                          />
                        </div>
                        <div className="slider-line" style={{ left: `${sliderPosition}%` }}>
                          <div className="slider-handle"></div>
                        </div>
                      </div>
                    )}

                    {viewMode === 'overlay' && (
                      <div className="single-video-wrapper">
                        <video 
                          ref={originalVideoRef}
                          src={previewUrl}
                          muted
                          loop
                          playsInline
                          style={{ display: 'none' }}
                        />
                        <video 
                          ref={processedVideoRef}
                          src={processedData.videoUrl}
                          muted={isMuted}
                          loop
                          playsInline
                          onTimeUpdate={handleTimeUpdate}
                          onLoadedMetadata={handleLoadedMetadata}
                          className="full-media"
                        />
                      </div>
                    )}

                    {viewMode === 'sideBySide' && (
                      <div className="side-by-side-grid">
                        <div className="grid-item">
                          <span>Original Input</span>
                          <video 
                            ref={originalVideoRef}
                            src={previewUrl}
                            muted
                            loop
                            playsInline
                            className="full-media"
                          />
                        </div>
                        <div className="grid-item">
                          <span>Segmentation Output</span>
                          <video 
                            ref={processedVideoRef}
                            src={processedData.videoUrl}
                            muted={isMuted}
                            loop
                            playsInline
                            onTimeUpdate={handleTimeUpdate}
                            onLoadedMetadata={handleLoadedMetadata}
                            className="full-media"
                          />
                        </div>
                      </div>
                    )}

                    {/* Custom Video Controls */}
                    <div className="custom-video-controls">
                      <button className="control-btn play-btn" onClick={handlePlayPause}>
                        {isPlaying ? (
                          <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor">
                            <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>
                          </svg>
                        ) : (
                          <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor">
                            <path d="M8 5v14l11-7z"/>
                          </svg>
                        )}
                      </button>

                      <span className="time-display">{formatTime(currentTime)}</span>

                      <input 
                        type="range" 
                        min="0" 
                        max={duration || 100} 
                        step="0.01"
                        value={currentTime} 
                        onChange={handleScrub}
                        className="timeline-slider"
                      />

                      <span className="time-display">{formatTime(duration)}</span>

                      <button className="control-btn mute-btn" onClick={handleMuteToggle}>
                        {isMuted ? (
                          <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor">
                            <path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.21.05-.42.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.03c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73 4.27 3zM12 4L9.91 6.09 12 8.18V4z"/>
                          </svg>
                        ) : (
                          <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor">
                            <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/>
                          </svg>
                        )}
                      </button>
                    </div>

                    <a href={processedData.videoUrl} download="segmented_output.mp4" className="btn btn-secondary download-btn">
                      Download Processed Video
                    </a>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Statistics Dashboard */}
          {fileType === 'image' && processedData && (
            <div className="stats-dashboard">
              <div className="stats-header">
                <h3>Performance Dashboard</h3>
                <span className="latency">Inference time: {processedData.inference_time_ms} ms</span>
              </div>
              <div className="bars-container">
                {processedData.stats.map(stat => (
                  <div key={stat.name} className="stat-row">
                    <div className="stat-label">
                      <span>{stat.name}</span>
                      <span>{stat.percentage}%</span>
                    </div>
                    <div className="progress-track">
                      <div 
                        className="progress-fill" 
                        style={{ 
                          width: `${stat.percentage}%`,
                          backgroundColor: CLASS_COLORS[stat.name] || '#555'
                        }}
                      ></div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
