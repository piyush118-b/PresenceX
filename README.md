# 🧑‍🎓 Smart Face Attendance System

A full-stack, real-time facial recognition attendance system built using **Streamlit**, **OpenCV**, and **DeepFace (FaceNet)**.

## 🌟 Features
1. **Dynamic Dataset Loading (Kaggle):** Colab notebook included to bulk-download datasets via `kagglehub` and extract face embeddings.
2. **Phase 1: Registration:** 
   - Enter your `Name` and `Roll Number`.
   - The system opens your webcam and captures a 10-second video.
   - 15-20 frames of your face are automatically extracted, and the FaceNet embeddings are generated and stored locally in a Pickle database (`embeddings.pkl`).
3. **Phase 2: Live Attendance:**
   - Look into your MacBook webcam.
   - Fast OpenCV Haar Cascade detects the face bounding box in real-time.
   - DeepFace (FaceNet) processes the cropped face, computes Cosine Similarity against the registration database, and securely marks attendance.
   - Results are saved automatically to `attendance.csv`.
4. **Clean Dashboard:** Streamlit UI to view, download, and track the daily and all-time attendance history.

---

## 💻 Tech Stack
- **Framework:** Streamlit
- **Face Recognition:** DeepFace (`Facenet`), OpenCV (Real-time detection)
- **Data Handling:** Pandas, Numpy
- **Metrics:** Scipy (Cosine Distance)

---

## 🚀 How to Run on MacBook

### Step 1: Install Dependencies
Open your Terminal and run:
```bash
cd /Users/piyush_18/Desktop/computer_vision/Smart_Face_Attendance_System/
pip install -r requirements.txt
```
*(If this is a fresh setup, it is highly recommended to create a virtual environment: `python3 -m venv venv && source venv/bin/activate`)*

### Step 2: Run the Application!
Run the clean Streamlit UI with the following command:
```bash
streamlit run app.py
```

### Step 3: Usage Instructions
1. Open your browser (`http://localhost:8501`).
2. Go to the **Register New User** tab.
3. Type in your Full Name and Roll Code. Click `Register & Capture Face`.
4. Allow your MacBook camera permissions if prompted (it will capture 10s of varied angles of your face).
5. Go to the **Mark Attendance** tab.
6. Click `Start Camera & Mark Attendance`.
7. Once recognized, your attendance is synced to `attendance.csv`! You can view reports in the **Attendance History** tab.

---

## ☁️ Google Colab Training Notebook (Optional Data Preprocessing)
If you want to train or generate embeddings for an entire Kaggle dataset rather than via webcam registration, check out:
- `Colab_Training_Notebook.ipynb`

### How to Use the Notebook
1. Upload it to [Google Colab](https://colab.research.google.com).
2. It uses `kagglehub` dynamically (`kagglehub.dataset_download("iashiqul/smart-attendance-dataset")`) to fetch data.
3. Automatically computes robust `FaceNet` embeddings and outputs a `kaggle_embeddings.pkl` file.
4. Download the `kaggle_embeddings.pkl` and rename it to `embeddings/embeddings.pkl` in your MacBook project directory. This acts as your pre-trained DB.

---

## 📁 Directory Structure
```
Smart_Face_Attendance_System/
│
├── app.py                      # Core Streamlit Web Application
├── Colab_Training_Notebook.ipynb # Cloud script for Kaggle dataset handling
├── requirements.txt            # Python dependencies
├── README.md                   # Instructions
│
├── database/                   # Contains raw images of registered users
├── embeddings/                 # Contains the embeddings.pkl database
└── attendance.csv              # Auto-generated CSV for marked attendance
```

## ✨ Troubleshooting
- **macOS Camera Permission:** Sometimes VSCode or Terminal lacks camera permissions. If the webcam acts up, go to `System Settings > Privacy & Security > Camera` and toggle on your Terminal / IDE.
- **Speed Issues:** Initial generation of your face might take a split second. We tuned the bounding boxes to fire every 5th frame making it mostly lag-free.
