import os
import librosa

def load_audio_files(base_dir):
    audio_data = {}
    for emotion in ["happy", "sad", "angry", "neutral"]:
        emotion_dir = os.path.join(base_dir, emotion)
        if not os.path.exists(emotion_dir):
            print(f"Warning: The directory '{emotion_dir}' does not exist.")
            continue
        
        audio_data[emotion] = []
        for filename in os.listdir(emotion_dir):
            if filename.endswith('.wav'):
                file_path = os.path.join(emotion_dir, filename)
                try:
                    audio, sr = librosa.load(file_path, sr=None)
                    audio_data[emotion].append((audio, sr))
                except Exception as e:
                    print(f"Warning: Could not load file '{file_path}'. Error: {e}")
    
    return audio_data