import unittest
from src.model import EmotionModel
import numpy as np

class TestEmotionModel(unittest.TestCase):

    def setUp(self):
        self.model = EmotionModel()
        self.X_train = np.random.rand(100, 13)  # Simulated feature data
        self.y_train = np.random.choice(['happy', 'sad', 'angry', 'neutral'], 100)  # Simulated labels

    def test_train_model(self):
        self.model.train(self.X_train, self.y_train)
        self.assertIsNotNone(self.model.svm, "Model should be trained and SVM should not be None")

    def test_predict_emotion(self):
        self.model.train(self.X_train, self.y_train)
        prediction = self.model.predict(self.X_train[0].reshape(1, -1))
        self.assertIn(prediction, ['happy', 'sad', 'angry', 'neutral'], "Prediction should be one of the emotion categories")

    def test_save_model(self):
        self.model.train(self.X_train, self.y_train)
        self.model.save_model("test_model.pkl")
        self.assertTrue(os.path.exists("test_model.pkl"), "Model file should be saved")

    def test_load_model(self):
        self.model.train(self.X_train, self.y_train)
        self.model.save_model("test_model.pkl")
        new_model = EmotionModel()
        new_model.load_model("test_model.pkl")
        prediction = new_model.predict(self.X_train[0].reshape(1, -1))
        self.assertIn(prediction, ['happy', 'sad', 'angry', 'neutral'], "Loaded model should predict valid emotions")

if __name__ == '__main__':
    unittest.main()