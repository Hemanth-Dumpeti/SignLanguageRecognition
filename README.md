<div align="center">

# 🤟 AI Sign Language Recognition System

### Real-Time American Sign Language (ASL) Recognition using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)]()
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?logo=streamlit)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)]()

An end-to-end **Deep Learning** application that recognizes **American Sign Language (ASL)** hand gestures in real time using **PyTorch**, **OpenCV**, and **Streamlit**. The application supports **live webcam recognition** and **image upload prediction**, making communication assistance more accessible and interactive.

---

</div>

# 📖 Project Overview

Sign language is one of the primary communication methods for people with hearing or speech impairments. This project aims to bridge the communication gap by developing an AI-powered system capable of recognizing hand gestures representing the ASL alphabet.

The model is trained using a **Convolutional Neural Network (CNN)** on the **ASL Alphabet Dataset**, enabling accurate classification of **29 different gesture classes**.

The project provides two prediction modes:

- 📷 Real-Time Webcam Recognition
- 🖼️ Image Upload Prediction through a Streamlit Web Application

---

# ✨ Features

- ✅ Real-Time Sign Language Recognition
- ✅ Deep Learning Model using CNN (PyTorch)
- ✅ Live Webcam Prediction with OpenCV
- ✅ Streamlit Web Application
- ✅ Image Upload Prediction
- ✅ Confidence Score
- ✅ Top-3 Predictions
- ✅ Clean and Interactive User Interface
- ✅ Easily Extendable for Future Improvements

---

# 🖼️ Application Preview

## Home Page

```
🤟 AI Sign Language Recognition

Upload Image

[ Choose File ]

Prediction

A

Confidence

99.84%

Top Predictions

🥇 A 99.84%
🥈 S 0.12%
🥉 R 0.04%
```

---

# 🏗️ Project Architecture

```
                ASL Dataset
                     │
                     ▼
          Image Preprocessing
        (Resize + Normalization)
                     │
                     ▼
          Convolutional Neural Network
                     │
                     ▼
              Model Training
                     │
                     ▼
         Saved Model (.pth File)
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
  Webcam Recognition      Streamlit App
          │                     │
          ▼                     ▼
    Live Prediction      Image Prediction
```

---

# 📂 Project Structure

```
SignLanguageRecognition/

│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── dataset/
│     └── train/
│
├── models/
│     └── sign_language_model.pth
│
├── outputs/
│
├── src/
│     ├── config.py
│     ├── dataset.py
│     ├── model.py
│     ├── train.py
│     ├── predict.py
│     ├── webcam.py
│     └── utils.py
│
└── assets/
```

---

# 🧠 Deep Learning Workflow

### Step 1 — Dataset Collection

- ASL Alphabet Dataset
- 29 Classes
- Approximately 87,000 Images

---

### Step 2 — Data Preprocessing

- Image Resize (128×128)
- Tensor Conversion
- Batch Loading using DataLoader

---

### Step 3 — CNN Model

The CNN consists of:

- Convolution Layers
- ReLU Activation
- MaxPooling
- Fully Connected Layers
- Softmax Prediction

---

### Step 4 — Model Training

Optimizer:

```
Adam
```

Loss Function:

```
CrossEntropyLoss
```

Framework:

```
PyTorch
```

---

### Step 5 — Prediction

The trained model predicts:

- Hand Gesture
- Confidence Score
- Top 3 Predictions

---

# 🛠️ Technologies Used

| Technology | Purpose |
|------------|----------|
| Python | Programming Language |
| PyTorch | Deep Learning |
| TorchVision | Image Processing |
| OpenCV | Webcam Integration |
| Streamlit | Web Application |
| Pillow | Image Handling |
| NumPy | Numerical Operations |

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/SignLanguageRecognition.git

cd SignLanguageRecognition
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

Activate

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Project

## Train the Model

```bash
python src/train.py
```

---

## Webcam Recognition

```bash
python src/webcam.py
```

---

## Streamlit Web App

```bash
streamlit run app.py
```

---

# 📊 Model Performance

| Metric | Value |
|---------|--------|
| Classes | 29 |
| Framework | PyTorch |
| Model | CNN |
| Training Accuracy | ~99% (Development Subset) |
| Prediction | Real-Time |
| Deployment | Streamlit |

> **Note:** The reported training accuracy was achieved on a development subset used for faster experimentation. Accuracy on unseen data may differ and should be evaluated separately.

---

# ⚠️ Challenges Faced

### TensorFlow Compatibility

Initially, the project was planned using TensorFlow. Due to compatibility issues with the Python environment, the project was migrated to **PyTorch**, resulting in a more stable and efficient development workflow.

---

### CPU-Based Training

Training on the complete dataset required significant computational time.

To speed up development:

- A representative subset was used during experimentation.
- The architecture was kept lightweight for CPU execution.

---

### Real-Time Prediction

Maintaining consistent preprocessing between training and webcam inference was essential for reliable predictions.

---

# 💡 Future Improvements

- 🔹 Transfer Learning (ResNet18 / MobileNetV3)
- 🔹 Sentence-Level Sign Language Recognition
- 🔹 Text-to-Speech Output
- 🔹 Multilingual Support
- 🔹 Cloud Deployment
- 🔹 Mobile Application
- 🔹 Gesture History
- 🔹 Performance Optimization

---

# 📷 Screenshots

Add screenshots here after running the project.

```
assets/

home.png

webcam.png

prediction.png
```

---

# 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Deep Learning
- Computer Vision
- CNN Architecture
- PyTorch
- OpenCV
- Streamlit Deployment
- Model Training
- Image Classification
- Real-Time AI Applications

---

# 🤝 Contributing

Contributions, feature suggestions, and improvements are always welcome.

1. Fork the repository
2. Create a new branch
3. Commit your changes
4. Push to your branch
5. Create a Pull Request

---

# 👨‍💻 Developer

**Hemanth Dumpeti**

AI • Machine Learning • Deep Learning • Computer Vision

LinkedIn: *(Add Your LinkedIn)*

GitHub: *(Add Your GitHub Profile)*

Email: *(Add Your Email)*

---

# ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub.

It motivates me to build more AI-powered open-source projects.

---

<div align="center">

## ⭐ Thank You for Visiting ⭐

Made with ❤️ using Python, PyTorch, OpenCV & Streamlit

</div>