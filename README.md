# 🅿️ Parking Space Detector

An AI-powered Parking Space Occupancy Detection System built using **YOLOv8** and **Streamlit**.

This application detects parking spaces from uploaded images and classifies them as **Occupied** or **Free**. It also counts the total number of parking spaces and displays the detection results with bounding boxes.

🌐 **Live Demo:** https://parkingspacedetector.streamlit.app

---

## 🚀 Features

- Upload parking lot images
- Detect parking spaces using YOLOv8
- Classify spaces as:
  - 🟢 Free
  - 🔴 Occupied
- Count total parking spaces
- Display annotated detection results
- Download processed images
- Interactive web interface using Streamlit

---

## 🛠️ Technologies Used

- Python
- YOLOv8 (Ultralytics)
- Streamlit
- OpenCV
- NumPy
- Pillow

---

## 📂 Project Structure

```text
parking_space_detector/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── profile.jpg            # Profile image for footer
│
├── models/
│   └── best.pt            # Trained YOLOv8 model
│
└── .streamlit/
    └── config.toml        # Streamlit configuration
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/parking_space_detector.git
cd parking_space_detector
```

### 2. Create virtual environment (optional)

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/Mac**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

Run the Streamlit app:

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

---

## 📖 How to Use

1. Open the application.
2. Upload a parking lot image (`jpg`, `jpeg`, or `png`).
3. Adjust the **Confidence Threshold** from the sidebar if needed.
4. The model will detect parking spaces and classify them as:

   - 🟢 **Free**
   - 🔴 **Occupied**

5. View:
   - Total Parking Spaces
   - Number of Free Spaces
   - Number of Occupied Spaces

6. Download the annotated image using the **Download Result** button.

---

## 🌐 Live Demo

Try the application online:

**https://parkingspacedetector.streamlit.app**

---

## 📸 Example Output

The application displays:

- Original Image
- Detected Image with Bounding Boxes
- Parking Statistics
- Downloadable Detection Result

---

## 👨‍💻 Author

**Noman Khan**

- AI / ML Developer
- Computer Vision Enthusiast
- YOLOv8 & Streamlit Projects

---

## ❤️ Acknowledgements

- YOLOv8 by Ultralytics
- Streamlit
- OpenCV
- Python Community

---

⭐ If you like this project, consider giving it a star on GitHub!
