import os
import librosa
import numpy as np
from model import EmotionModel

print("🚀 Starting Emotion Analyzer...")
import sounddevice as sd
from scipy.io.wavfile import write

def record_audio(filename="test.wav", duration=5, fs=44100):
    print("🎤 Recording... Speak now!")
    
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()

    # Convert to 1D
    audio = audio.flatten()

    # Normalize audio
    audio = audio / np.max(np.abs(audio))

    write(filename, fs, audio)
    
    print("✅ Recording saved as", filename)

# ✅ Base directory (silence-analyzer)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 🎧 Feature extraction for dataset
def extract_features(file):
    y, sr = librosa.load(file, duration=3)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

# 🎧 Safe feature extraction (for prediction)
def get_features(signal, sr):
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    
    if mfcc.shape[1] == 0:
        return np.zeros(13)
    
    return np.mean(mfcc.T, axis=0)

X = []
y = []

emotions = ["happy", "sad", "angry", "neutral"]

print("\n🔍 Checking dataset...")

# 📂 Load dataset
for emotion in emotions:
    folder = os.path.join(BASE_DIR, "dataset", emotion)
    
    print(f"Looking in: {folder}")

    if not os.path.exists(folder):
        print(f"❌ Folder not found: {folder}")
        continue

    files = os.listdir(folder)
    print(f"Files: {files}")

    for file in files:
        try:
            path = os.path.join(folder, file)
            features = extract_features(path)
            X.append(features)
            y.append(emotion)
        except Exception as e:
            print(f"Error reading {file}: {e}")

# ❌ No data check
if len(X) == 0:
    print("❌ No dataset found. Please add audio files.")
    exit()

# 🤖 Train model
model = EmotionModel()
model.train(X, y)

print("\n✅ Model trained successfully!")

# 🎧 Analyze test audio
def analyze_audio(file):
    y_audio, sr = librosa.load(file)

    mid = len(y_audio) // 2
    before = y_audio[:mid]
    after = y_audio[mid:]

    # ✅ Use safe feature extraction
    before_feat = get_features(before, sr)
    after_feat = get_features(after, sr)

    before_emotion = model.predict([before_feat])[0]
    after_emotion = model.predict([after_feat])[0]

    print("\n🎧 RESULT:")
    print("Before:", before_emotion)
    print("After:", after_emotion)

    if before_emotion != after_emotion:
        print("⚠️ Emotional gap detected!")
    else:
        print("No major emotional change.")


# 🎤 Record live audio
test_path = os.path.join(BASE_DIR, "test.wav")

record_audio(test_path, duration=5)

analyze_audio(test_path)