import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [clipLimit, setClipLimit] = useState(2.0);
  const [mode, setMode] = useState("webcam");
  
  // FEATURE STATES
  const [heatmapMode, setHeatmapMode] = useState(false);
  const [edgeMode, setEdgeMode] = useState(false);
  const [yoloMode, setYoloMode] = useState(false);
  const [zoomMode, setZoomMode] = useState(false);

  // --- HANDLERS ---
  const handleSliderChange = async (event) => {
    const newVal = event.target.value;
    setClipLimit(newVal);
    try { await axios.post(`http://localhost:8000/update_settings/${newVal}`); } catch (e) {}
  };

  const handleModeChange = async (newMode) => {
    setMode(newMode);
    try { await axios.post(`http://localhost:8000/set_mode/${newMode}`); } catch (e) {}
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
    } catch (e) {}
  };

  // --- FEATURE TOGGLES ---
  const toggleHeatmap = async () => {
    const newVal = !heatmapMode;
    setHeatmapMode(newVal);
    await axios.post(`http://localhost:8000/toggle_heatmap/${newVal ? 1 : 0}`);
  };

  const toggleEdges = async () => {
    const newVal = !edgeMode;
    setEdgeMode(newVal);
    await axios.post(`http://localhost:8000/toggle_edges/${newVal ? 1 : 0}`);
  };

  const toggleYolo = async () => {
    const newVal = !yoloMode;
    setYoloMode(newVal);
    await axios.post(`http://localhost:8000/toggle_yolo/${newVal ? 1 : 0}`);
  };

  const toggleZoom = async () => {
    const newVal = !zoomMode;
    setZoomMode(newVal);
    await axios.post(`http://localhost:8000/toggle_zoom/${newVal ? 1 : 0}`);
  };

  return (
    <div className="App-header">
      <h1 style={{ color: "#61dafb" }}>GPU-Accelerated Low Vision Aid</h1>

      <div className="controls-container">
        {/* GROUP 1 */}
        <div className="control-group">
          <h3>1. Source</h3>
          <div className="button-group">
            <button className={mode === "webcam" ? "active-btn" : ""} onClick={() => handleModeChange("webcam")}>Webcam</button>
            <button className={mode === "image" ? "active-btn" : ""} onClick={() => document.getElementById('fileInput').click()}>Upload</button>
            <input id="fileInput" type="file" accept="image/*" onChange={handleFileUpload} style={{ display: "none" }} />
          </div>
        </div>

        {/* GROUP 2 */}
        <div className="control-group">
          <h3>2. Contrast</h3>
          <input type="range" min="0.0" max="10.0" step="0.1" value={clipLimit} onChange={handleSliderChange} className="slider"/>
          <p>{clipLimit}</p>
        </div>

        {/* GROUP 3 */}
        <div className="control-group">
          <h3>3. Modes</h3>
          <div className="button-group">
            <button 
              className={heatmapMode ? "active-btn feature-btn" : "feature-btn"} 
              onClick={toggleHeatmap} 
              style={{ backgroundColor: heatmapMode ? "#ff4757" : "#555" }}>
               Heatmap
            </button>
            <button 
              className={edgeMode ? "active-btn feature-btn" : "feature-btn"} 
              onClick={toggleEdges} 
              style={{ backgroundColor: edgeMode ? "#2ed573" : "#555" }}>
               Edges
            </button>
            <button 
              className={yoloMode ? "active-btn feature-btn" : "feature-btn"} 
              onClick={toggleYolo} 
              style={{ backgroundColor: yoloMode ? "#ffa502" : "#555" }}>
               AI Labels
            </button>
            <button 
              className={zoomMode ? "active-btn feature-btn" : "feature-btn"} 
              onClick={toggleZoom} 
              style={{ backgroundColor: zoomMode ? "#3742fa" : "#555" }}>
               Zoom
            </button>
          </div>
        </div>
      </div>

      <div className="video-container">
        <img src="http://localhost:8000/video_feed" alt="Stream" className="video-feed"/>
      </div>

      <p className="footer">Architecture: Python FastAPI + React + YOLOv3-Tiny (AI)</p>
    </div>
  );
}

export default App;