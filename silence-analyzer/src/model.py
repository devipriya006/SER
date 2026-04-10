class EmotionModel:
    def __init__(self):
        from sklearn import svm
        self.model = svm.SVC()

    def train(self, X, y):
        self.model.fit(X, y)

    def save_model(self, filename):
        import joblib
        joblib.dump(self.model, filename)

    def load_model(self, filename):
        import joblib
        self.model = joblib.load(filename)

    def predict(self, X):
        return self.model.predict(X)