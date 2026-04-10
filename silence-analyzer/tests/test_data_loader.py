import os
import unittest
from src.data_loader import load_audio_files

class TestDataLoader(unittest.TestCase):

    def setUp(self):
        self.valid_directory = 'dataset/happy'
        self.invalid_directory = 'dataset/non_existent'
        self.corrupted_file = 'dataset/happy/corrupted.wav'  # Assume this file is corrupted for testing

    def test_load_audio_files_valid(self):
        audio_files = load_audio_files(self.valid_directory)
        self.assertTrue(len(audio_files) > 0)

    def test_load_audio_files_invalid_directory(self):
        with self.assertRaises(FileNotFoundError):
            load_audio_files(self.invalid_directory)

    def test_load_audio_files_corrupted_file(self):
        # Assuming the function handles corrupted files gracefully
        audio_files = load_audio_files(self.valid_directory)
        self.assertNotIn(self.corrupted_file, audio_files)

if __name__ == '__main__':
    unittest.main()