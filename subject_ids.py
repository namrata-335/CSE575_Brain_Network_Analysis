import os
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the binary feature matrix
X = np.load(os.path.join(script_dir, 'extracted_features_X.npy'))
subject_ids = np.load(os.path.join(script_dir, 'subject_ids.npy'))

print("Matrix Shape (Subjects, Features):", X.shape)
print("First 5 Subject IDs:", subject_ids[:5])
print("First subject's first 5 feature values:", X[0, :5])