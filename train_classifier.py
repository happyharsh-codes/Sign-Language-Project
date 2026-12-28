import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import numpy as np

with open("./data.pickle", "rb") as f:
    data_dict = pickle.load(f)

data = data_dict["data"]
labels = data_dict["label"]

if len(data) != len(labels):
    raise ValueError("The number of data samples does not match the number of labels.")

single_hand_samples = [
    (sample, label)
    for sample, label in zip(data, labels)
    if len(sample) == 42
]
if not single_hand_samples:
    raise ValueError("No single-hand samples with 42 features were found.")

skipped_samples = len(data) - len(single_hand_samples)
if skipped_samples:
    print(f"Skipped {skipped_samples} samples that do not contain one hand.")

data, labels = zip(*single_hand_samples)
data = np.asarray(data)
labels = np.asarray(labels)

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

model = RandomForestClassifier()

model.fit(x_train, y_train)

y_predict = model.predict(x_test)

score = accuracy_score(y_predict, y_test)

print("\n==== Model Training Complete ====")
print(f"Accuracy: {score*100}%")


#saving the model
with open("model.p", "wb") as f:
    pickle.dump({"model": model}, f)