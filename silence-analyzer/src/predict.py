import os
import librosa
import numpy as np
from sklearn.externals import joblib
from feature_extraction import extract_features

def split_audio(audio_path):
    audio, sr = librosa.load(audio_path, sr=None)
    mid_point = len(audio) // 2
    return audio[:mid_point], audio[mid_point:], sr

def predict_emotion(model, audio_path):
    try:
        audio_part1, audio_part2, sr = split_audio(audio_path)
        features_part1 = extract_features(audio_part1, sr)
        features_part2 = extract_features(audio_part2, sr)

        features = np.array([features_part1, features_part2])
        predictions = model.predict(features)
        return predictions
    except Exception as e:
        print(f"Error predicting emotion for {audio_path}: {e}")
        return None

def load_model(model_path):
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

if __name__ == "__main__":
    model_path = "path/to/your/model.pkl"  # Update with your model path
    audio_path = "path/to/your/audio/file.wav"  # Update with your audio file path

    model = load_model(model_path)
    if model:
        predictions = predict_emotion(model, audio_path)
        if predictions is not None:
            print(f"Predicted emotions: {predictions}")