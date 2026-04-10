# Speech Emotion Recognition (CNN + LSTM)

A Deep Learning pipeline that classifies human emotion from raw audio using a hybrid Convolutional Neural Network (CNN) and Long Short-Term Memory (LSTM) architecture. 

This project processes raw audio files, extracts Mel-Frequency Cepstral Coefficients (MFCCs), and utilizes a sliding-window approach for live, real-time emotion prediction via a microphone.

## 🛠️ Tech Stack
* **Language:** Python 3.11
* **Audio Processing:** Librosa, Sounddevice
* **Deep Learning:** TensorFlow / Keras
* **Data Science:** Scikit-learn, NumPy, Matplotlib

## 📂 Project Structure & Setup
Before running the code, you need to set up the proper folder structure so the scripts know where to find and save data.

1. **Create the Data Folder:** Create a folder named `data/` in the root of your project directory.
2. **Add the Dataset:** Download the RAVDESS Audio-only dataset. Extract the folders (e.g., `Actor_01`, `Actor_02`) and place them directly into your new `data/` folder.
3. **Create the Models Folder:** Create a folder named `models/` in the root directory. (Note: The training script will generate this automatically if missing, and will save your trained `.keras` files and `classes.npy` labels here).

Your final project tree should look exactly like this:
```text
SER_Project/
│
├── data/                   # Put RAVDESS Actor_XX folders here
├── models/                 # Trained models and label encoders save here
├── src/                    
│   ├── preprocess.py       
│   ├── train.py            
│   ├── predict.py          
│   └── utils.py            
├── requirements.txt        
└── .gitignore
```

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place the RAVDESS dataset `(https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)`into a `data/` directory.      
3. Run `python src/preprocess.py` to augment audio and extract MFCCs.
4. Run `python src/train.py` to build and train the neural network.
5. Run `python src/predict.py` to test the model live using your microphone.

## 🧠 Model Architecture
* **Feature Extraction:** CNN layers identify spatial acoustic features (sharpness, intensity, noise).
* **Temporal Sequence:** LSTM layers process the flow of the audio over time.
* **Anti-Overfitting:** Incorporates Batch Normalization, L2 Regularization, and heavy Dropouts (0.4/0.5), alongside Early Stopping.

## ⚠️ Known Limitations & Technical Constraints

### 1. The "Energy vs. Tone" Confusion (Sad vs. Calm)
**The Limitation:** The model occasionally confuses low-energy emotions (Sadness) with neutral states (Calm), or high-energy emotions (Happy) with aggression (Angry).
**Why it happens:** The model relies purely on MFCCs, which are excellent at capturing the "texture" and volume of a voice, but struggle to isolate subtle pitch variations. Since both sadness and calmness have a slow tempo and low volume, their MFCC matrices look mathematically similar.

### 2. The Fixed-Input Shape Constraint
**The Limitation:** Neural networks require fixed mathematical dimensions. The CNN+LSTM is hardcoded to accept exactly 3 seconds of audio (174 time-steps).
**Why it happens:** Deep learning layers cannot process dynamic lengths dynamically without severe performance costs. 
**The Mitigation:** We implemented a **Sliding Window Chunking** algorithm in `predict.py` that chops longer audio into overlapping 3-second frames and averages the predictions, allowing for fluid, real-time analysis regardless of sentence length.

### 3. Dataset Size & Generalization
**The Limitation:** Peak validation accuracy sits around 55-60%.
**Why it happens:** The RAVDESS dataset contains highly theatrical, simulated emotions from a small pool of actors. Training a massive DL architecture on a small dataset leads to overfitting. Data augmentation (pitch shifting, noise injection) was used to expand the dataset from 1,440 to 5,760 samples, which stabilized the learning curve and prevented total memorization.
