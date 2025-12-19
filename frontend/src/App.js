import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [clipLimit, setClipLimit] = useState(2.0);
  const [mode, setMode] = useState("webcam");
  
  // NEW STATES FOR FEATURES
  const [heatmapMode, setHeatmapMode] = useState(false);
  const [edgeMode, setEdgeMode] = useState(false);

  // --- HANDLERS ---

  const handleSliderChange = async (event) => {
    const newVal = event.target.value;
    setClipLimit(newVal);
    try {
      await axios.post(`http://localhost:8000/update_settings/${newVal}`);
    } catch (error) { console.error(error); }
  };

  const handleModeChange = async (newMode) => {
    setMode(newMode);
    try {
      await axios.post(`http://localhost:8000/set_mode/${newMode}`);
    } catch (error) { console.error(error); }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    try {
      await axios.post("http://localhost:8000/upload_image", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setMode("image");
    } catch (error) { console.error(error); }
  };

  // NEW: Feature Toggles
  const toggleHeatmap = async () => {
    const newVal = !heatmapMode;
    setHeatmapMode(newVal);
    // Send 1 for True, 0 for False
    try {
      await axios.post(`http://localhost:8000/toggle_heatmap/${newVal ? 1 : 0}`);
    } catch (error) { console.error(error); }
  };

  const toggleEdges = async () => {
    const newVal = !edgeMode;
    setEdgeMode(newVal);
    try {
      await axios.post(`http://localhost:8000/toggle_edges/${newVal ? 1 : 0}`);
    } catch (error) { console.error(error); }
  };

  return (
    <div className="App-header">
      <h1 style={{ color: "#61dafb" }}>GPU-Accelerated Low Vision Aid</h1>

      {/* CONTROLS CONTAINER */}
      <div className="controls-container">
        
        {/* GROUP 1: SOURCE */}
        <div className="control-group">
          <h3>1. Source</h3>
          <div className="button-group">
            <button 
              className={mode === "webcam" ? "active-btn" : ""}
              onClick={() => handleModeChange("webcam")}
            >
              Webcam
            </button>
            <button 
              className={mode === "image" ? "active-btn" : ""}
              onClick={() => document.getElementById('fileInput').click()}
            >
              Upload
            </button>
            <input 
              id="fileInput" type="file" accept="image/*" 
              onChange={handleFileUpload} style={{ display: "none" }} 
            />
          </div>
        </div>

        {/* GROUP 2: CONTRAST */}
        <div className="control-group">
          <h3>2. Contrast</h3>
          <input 
            type="range" min="0.0" max="10.0" step="0.1" 
            value={clipLimit} onChange={handleSliderChange}
            className="slider"
          />
          <p>{clipLimit}</p>
        </div>

        {/* GROUP 3: SPECIAL MODES (NEW) */}
        <div className="control-group">
          <h3>3. Modes</h3>
          <div className="button-group">
            <button 
              className={heatmapMode ? "active-btn feature-btn" : "feature-btn"}
              onClick={toggleHeatmap}
              style={{ backgroundColor: heatmapMode ? "#ff4757" : "#555" }}
            >
                Heatmap
            </button>
            <button 
              className={edgeMode ? "active-btn feature-btn" : "feature-btn"}
              onClick={toggleEdges}
              style={{ backgroundColor: edgeMode ? "#2ed573" : "#555" }}
            >
                Edges
            </button>
          </div>
        </div>

      </div>

      {/* VIDEO FEED */}
      <div className="video-container">
        <img 
          src="http://localhost:8000/video_feed" 
          alt="Processed Stream" 
          className="video-feed"
        />
      </div>

      <p className="footer">
        Architecture: Python FastAPI (Backend) + React (Frontend) + Numba (Parallel Engine)
      </p>
    </div>
  );
}

export default App;