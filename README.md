# 🎯 Context-Aware Student Attention Detection System

An AI-powered real-time computer vision system that analyzes student attention using webcam input. The system combines eye tracking, head pose estimation, blink detection, hand movement analysis, and object detection (phone detection) to classify user attention states and generate a Focus Score (0–100%).

## 🚀 Features

### 👁️ Multi-Modal Attention Tracking
- Eye gaze detection (left, right, center, down)
- Blink detection for drowsiness analysis
- Head pose estimation (up, down, left, right)
- Hand movement detection (writing behavior)
- Phone detection using YOLOv8

### 🧠 Intelligent Decision Engine
Classifies user behavior into:
- **Focused (Screen)** - Looking at monitor
- **Focused (Reading)** - Looking down, not writing
- **Focused (Writing)** - Hand movement detected
- **Distracted** - Looking away from screen
- **Drowsy** - Eyes closed or low blink rate

### 📊 Attention Scoring System
- % time eyes are on screen
- Random eye movement tracking
- Blink rate analysis
- Weighted real-time Focus Score (0–100%)

### 👓 Glasses-Friendly Design
- Confidence-based eye tracking
- Fallback mechanisms using head pose
- Temporal smoothing for stable predictions

### ⚡ Performance Optimized
- GPU acceleration (RTX 4060 support)
- Frame skipping for heavy models
- Lightweight MediaPipe-based pipeline
- Real-time FPS optimization

### 🖥️ Streamlit Dashboard
- Live webcam feed
- Real-time attention state
- Focus score visualization
- Eye behavior metrics

## 🏗️ Project Structure

```
Context-Aware-Attention-Detection/
│
├── app/
│   └── dashboard.py
│
├── modules/
│   ├── face_mesh.py
│   ├── eye_tracking.py
│   ├── blink_detection.py
│   ├── head_pose.py
│   ├── hand_movement.py
│   ├── object_detection.py
│   ├── decision_engine.py
│   ├── attention_score.py
│   └── confidence_fusion.py
│
├── models/
│   └── yolov8n.pt
│
├── main.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### 1️⃣ Clone Repository
```bash
git clone https://github.com/your-username/context-aware-attention.git
cd context-aware-attention
```

### 2️⃣ Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate   # Windows
# or
source venv/bin/activate  # Linux/Mac
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Download YOLO Model
Download `yolov8n.pt` from [Ultralytics YOLOv8](https://github.com/ultralytics/assets/releases) and place it in the `models/` directory.

## ▶️ Usage

### 🚀 Run Full System
```bash
python main.py
```
Press `q` to quit the application.

### 🌐 Run Streamlit Dashboard
```bash
streamlit run app/dashboard.py
```
Access the dashboard at `http://localhost:8501`

## 📸 Screenshots

### 🖥️ Dashboard Interface
[Add Screenshot Here: Streamlit Dashboard]

### 🎥 Real-Time Detection
[Add Screenshot Here: Webcam with Face Mesh + Gaze Tracking]

### 📊 Attention Score Output
[Add Screenshot Here: Focus Score Visualization]

## 🧠 System Workflow

1. Capture webcam feed using OpenCV
2. Extract facial landmarks using MediaPipe Face Mesh
3. Perform eye gaze tracking and blink detection
4. Estimate head pose using facial geometry
5. Detect writing behavior using motion analysis
6. Detect phone using YOLOv8
7. Fuse all signals using decision engine
8. Compute real-time attention score
9. Display results via Streamlit UI

## ⚡ Performance Optimization

- GPU acceleration using PyTorch CUDA
- YOLO inference every few frames
- Frame resizing for faster processing
- Temporal smoothing for stable predictions
- Lightweight MediaPipe-based facial tracking

## ⚠️ Limitations

- Performance depends on lighting conditions
- Webcam quality affects accuracy
- Writing detection is motion-based (not semantic)
- Streamlit introduces slight latency
- Requires modern Python 3.8+ environment

## 🔮 Future Improvements

- 📱 Mobile application integration
- 🧑‍🤝‍🧑 Multi-student classroom tracking
- 🎭 Emotion recognition (stress, boredom, engagement)
- ☁️ Cloud-based analytics dashboard
- 🎤 Voice and audio attention detection
- 📊 Personalized learning analytics system

## 💡 Applications

- Smart classrooms
- Online learning platforms
- Exam proctoring systems
- Student engagement analytics
- Productivity monitoring tools

## 👨‍💻 Author

**Vaibhav Gupta**
- B.Tech CSE (AI & ML)
- VIT Bhopal

## 📧 Contact & Support

For questions, issues, or suggestions, please open an [GitHub Issue](https://github.com/your-username/context-aware-attention/issues).

## ⭐ Support

If you like this project, please ⭐ the repository and share it!

---

**Last Updated:** April 2, 2026
