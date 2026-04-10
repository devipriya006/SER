def detect_silence(audio, threshold=0.01):
    silence = []
    for i in range(len(audio)):
        if abs(audio[i]) < threshold:
            silence.append(i)
    return silence

def load_audio_file(file_path):
    try:
        import librosa
        audio, sr = librosa.load(file_path, sr=None)
        return audio, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

def is_audio_corrupted(audio):
    return audio is None or len(audio) == 0