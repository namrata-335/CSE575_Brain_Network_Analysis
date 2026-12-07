import numpy as np

# Load the binary feature matrix
X = np.load('extracted_features_X.npy')
subject_ids = np.load('subject_ids.npy')

print("Matrix Shape (Subjects, Features):", X.shape)
print("First 5 Subject IDs:", subject_ids[:5])
print("First subject's first 5 feature values:", X[0, :5])