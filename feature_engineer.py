import os
import glob
import itertools
import numpy as np
import pandas as pd
from scipy.io import loadmat
import scipy.sparse as sp
import scipy.linalg as LA
import bct
import networkx as nx

# Find the normalized folder (data/normalized next to this script)
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(script_dir, 'data', 'normalized')

#glob will find every single .mat file, even if it is nested inside sub folders
mat_files = sorted(glob.glob(os.path.join(base_dir, '**', '*.mat'), recursive=True))

if not mat_files:
    print(f"Error: No .mat files found in {base_dir}. Check folder path.")
    exit(1)

print(f"Found {len(mat_files)} normalized .mat files. Starting feature extraction...")

all_features = []
subject_ids = []

for file_path in mat_files:
    filename = os.path.basename(file_path)
    subject_id = filename.split('_')[0]  # Extracts subject ID (e.g., M87102217) which is before the underscore
    
    try:
        # Load .mat file
        mat_data = loadmat(file_path)
        matrix_key = [k for k in mat_data.keys() if not k.startswith('__')][0]
        raw_matrix = mat_data[matrix_key]
        
        # Convert to dense 70x70 array
        if sp.issparse(raw_matrix):
            connectivity_matrix = raw_matrix.toarray()
        else:
            connectivity_matrix = np.array(raw_matrix)
            
        # Ensure shape is (70, 70)
        if connectivity_matrix.shape != (70, 70):
            print(f"Skipping {filename}: unexpected shape {connectivity_matrix.shape}")
            continue

        # Extract Topological Features
        #  Clustering coefficients (70,)
        #clustering_coef_wu: Clustering Coefficient - Weighted, Undirected
        #calculates how tightly interconnected each brain region's neighbors are
        clustering_coeffs = bct.clustering_coef_wu(connectivity_matrix)
        
        # B. PageRank vector (70,)
        G = nx.from_numpy_array(connectivity_matrix)
        pagerank_dict = nx.pagerank(G, weight='weight')
        pagerank_vector = np.array(list(pagerank_dict.values()))
        
        # C. Communicability (70x70) -> Extract upper triangle features
        communicability_matrix = LA.expm(connectivity_matrix)
        comm_upper = communicability_matrix[np.triu_indices(70, k=1)]
        
        # Combine features into a single 1D feature vector
        subject_feature_vector = np.concatenate([
            clustering_coeffs,
            pagerank_vector,
            comm_upper
        ])
        
        all_features.append(subject_feature_vector)
        subject_ids.append(subject_id)
        
    except Exception as e:
        print(f"Error processing {filename}: {e}")

# 3. Convert to arrays and save
X = np.array(all_features)
subject_ids = np.array(subject_ids)

print("\n--- Feature Extraction Complete ---")
print(f"Final Feature Matrix Shape (X): {X.shape}")
print(f"Total Subjects Processed: {len(subject_ids)}")

np.save(os.path.join(script_dir, 'extracted_features_X.npy'), X)
np.save(os.path.join(script_dir, 'subject_ids.npy'), subject_ids)

# 4. Generate Clean Column Headers
columns = []
for i in range(70):
    columns.append(f'cluster_node_{i+1}')
for i in range(70):
    columns.append(f'pagerank_node_{i+1}')
for i, j in itertools.combinations(range(70), 2):
    columns.append(f'comm_pair_{i+1}_{j+1}')

# 5. Build and Save Organized CSV
df = pd.DataFrame(X, columns=columns)
df.insert(0, 'Subject_ID', subject_ids)

output_csv = os.path.join(script_dir, 'organized_brain_features.csv')
df.to_csv(output_csv, index=False)
print(f"Successfully saved normalized features to '{output_csv}'!")