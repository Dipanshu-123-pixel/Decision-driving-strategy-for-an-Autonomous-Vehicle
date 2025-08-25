import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import QApplication, QMainWindow, QTextEdit, QPushButton, QLabel, QFileDialog  # type: ignore
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from genetic_selection import GeneticSelectionCV

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Driving Decision Strategy")
        self.setGeometry(0, 0, 1366, 700)

        self.filename = ""
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.classifier = None
        self.rf_acc, self.mlp_acc, self.dds_acc = None, None, None

        self.label = QLabel("Dataset will be displayed here", self)
        self.label.setGeometry(50, 120, 1200, 300)

        self.uploadButton = QPushButton("Upload Dataset", self)
        self.uploadButton.setGeometry(50, 450, 200, 50)
        self.uploadButton.clicked.connect(self.upload)

        self.splitButton = QPushButton("Split Dataset", self)
        self.splitButton.setGeometry(300, 450, 200, 50)
        self.splitButton.clicked.connect(self.generateTrainTestData)

        self.rfButton = QPushButton("Run Random Forest Algorithm", self)
        self.rfButton.setGeometry(550, 450, 300, 50)
        self.rfButton.clicked.connect(self.runRandomForest)

        self.mlpButton = QPushButton("Run MLP Algorithm", self)
        self.mlpButton.setGeometry(900, 450, 200, 50)
        self.mlpButton.clicked.connect(self.runMLP)

        self.ddsButton = QPushButton("Run DDS with Genetic Algorithm", self)
        self.ddsButton.setGeometry(1150, 450, 300, 50)
        self.ddsButton.clicked.connect(self.runDDS)

        self.graphButton = QPushButton("Accuracy Comparison Graph", self)
        self.graphButton.setGeometry(50, 520, 300, 50)
        self.graphButton.clicked.connect(self.graph)

        self.predictButton = QPushButton("Predict", self)
        self.predictButton.setGeometry(400, 520, 200, 50)
        self.predictButton.clicked.connect(self.predictType)

        self.textEdit = QTextEdit(self)
        self.textEdit.setGeometry(50, 600, 1200, 200)

    def upload(self):
        self.filename, _ = QFileDialog.getOpenFileName(self, "Select dataset file", "DrivingDataset")
        self.textEdit.clear()
        self.textEdit.append(self.filename + " loaded\n")

    def generateTrainTestData(self):
        self.textEdit.clear()
        train = pd.read_csv(self.filename)
        train.drop(['trajectory_id', 'start_time', 'end_time'], axis=1, inplace=True)
        train['labels'] = LabelEncoder().fit_transform(train['labels'])
        X = train.iloc[:, :-1].values
        y = train.iloc[:, -1].values
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.textEdit.append(f"Dataset Length: {len(X)}\n")
        self.textEdit.append(f"Splitted Training Length: {len(self.X_train)}\n")
        self.textEdit.append(f"Splitted Test Length: {len(self.X_test)}\n\n")

    def prediction(self, X_test):
        return self.classifier.predict(X_test)

    def cal_accuracy(self, y_test, y_pred, details):
        accuracy = accuracy_score(y_test, y_pred) * 100
        self.textEdit.append(f"{details}\n\n")
        self.textEdit.append(f"Accuracy: {accuracy}\n\n")
        return accuracy

    def runRandomForest(self):
        self.textEdit.clear()
        rfc = RandomForestClassifier(n_estimators=2, random_state=0)
        rfc.fit(self.X_train, self.y_train)
        self.textEdit.append("Random Forest Prediction Results\n")
        prediction_data = self.prediction(self.X_test)
        random_precision = precision_score(self.y_test, prediction_data, average='macro') * 100
        random_recall = recall_score(self.y_test, prediction_data, average='macro') * 100
        random_fmeasure = f1_score(self.y_test, prediction_data, average='macro') * 100
        self.rf_acc = accuracy_score(self.y_test, prediction_data) * 100
        self.textEdit.append(f"Random Forest Precision: {random_precision}\n")
        self.textEdit.append(f"Random Forest Recall: {random_recall}\n")
        self.textEdit.append(f"Random Forest FMeasure: {random_fmeasure}\n")
        self.textEdit.append(f"Random Forest Accuracy: {self.rf_acc}\n")
        self.classifier = rfc

    def runMLP(self):
        self.textEdit.clear()
        cls = MLPClassifier(random_state=1, max_iter=10)
        cls.fit(self.X_train, self.y_train)
        self.textEdit.append("Multilayer Perceptron Classifier (MLP) Prediction Results\n")
        prediction_data = self.prediction(self.X_test)
        mlp_precision = precision_score(self.y_test, prediction_data, average='macro') * 100
        mlp_recall = recall_score(self.y_test, prediction_data, average='macro') * 100
        mlp_fmeasure = f1_score(self.y_test, prediction_data, average='macro') * 100
        self.mlp_acc = accuracy_score(self.y_test, prediction_data) * 100
        self.textEdit.append(f"Multilayer Perceptron Precision: {mlp_precision}\n")
        self.textEdit.append(f"Multilayer Perceptron Recall: {mlp_recall}\n")
        self.textEdit.append(f"Multilayer Perceptron FMeasure: {mlp_fmeasure}\n")
        self.textEdit.append(f"Multilayer Perceptron Accuracy: {self.mlp_acc}\n")

    def runDDS(self):
        self.textEdit.clear()
        dds = RandomForestClassifier(n_estimators=45, random_state=42)
        selector = GeneticSelectionCV(dds, cv=5, verbose=1, scoring="accuracy", max_features=5,
                                      n_population=10, crossover_proba=0.5, mutation_proba=0.2,
                                      n_generations=50, crossover_independent_proba=0.5,
                                      mutation_independent_proba=0.05, tournament_size=3, n_gen_no_change=5,
                                      caching=True, n_jobs=-1)
        selector = selector.fit(self.X_train, self.y_train)
        self.textEdit.append("DDS Prediction Results\n")
        prediction_data = self.prediction(self.X_test)
        dds_precision = precision_score(self.y_test, prediction_data, average='macro') * 100
        dds_recall = recall_score(self.y_test, prediction_data, average='macro') * 100
        dds_fmeasure = f1_score(self.y_test, prediction_data, average='macro') * 100
        self.dds_acc = accuracy_score(self.y_test, prediction_data) * 100
        self.textEdit.append(f"DDS Precision: {dds_precision}\n")
        self.textEdit.append(f"DDS Recall: {dds_recall}\n")
        self.textEdit.append(f"DDS FMeasure: {dds_fmeasure}\n")
        self.textEdit.append(f"DDS Accuracy: {self.dds_acc}\n")
        self.classifier = selector

    def graph(self):
        height = [self.rf_acc, self.mlp_acc, self.dds_acc]
        bars = ('Random Forest Accuracy', 'MLP Accuracy', 'DDS with Genetic Algorithm Accuracy')
        y_pos = np.arange(len(bars))
        plt.bar(y_pos, height)
        plt.xticks(y_pos, bars)
        plt.show()

    def predictType(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Select dataset file", "DrivingDataset")
        self.textEdit.clear()
        self.textEdit.append(filename + " loaded\n")
        test = pd.read_csv(filename)
        test.drop(['trajectory_id', 'start_time', 'end_time'], axis=1, inplace=True)
        test = test.values
        predict = self.classifier.predict(test)
        for i in range(len(test)):
            if predict[i] == 0:
                self.textEdit.append(f"{str(test[i])} : Decision Strategy is : Lane Change\n")
            if predict[i] == 1:
                self.textEdit.append(f"{str(test[i])} : Decision Strategy is : Speed\n")
            if predict[i] == 2:
                self.textEdit.append(f"{str(test[i])} : Decision Strategy is : Steering Angle\n")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
