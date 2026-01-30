import sys
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from tqdm import tqdm  # Pour la barre de progression 
import joblib
from ModelMDN import MDN, gmm_cdf

DATA_FILE = 'TestCaseFirstRNGMergedAugmented.pkl'
OUTPUT_FILE = 'TestCaseFirstRNGMergedAugmentedGELU.pth'
PIPELINE_FILE = 'PipelineFirstRNGMergedAugmentedGELU.save'
SCALER_Y_FILE = 'ScalerFirstRNGMergedAugmentedGELU.save'

OPERATION = 'Sum'

BATCH_SIZE = 128
EPOCHS = 75
LR = 1e-3
SUBSAMPLE = 1500
N_GAUSSIANS = 4
HIDDEN_SIZE = 256

MAX_SIGMA = 1.0

class AlgebraDataset(Dataset):
    def __init__(self, X_tensor, Y_list_scaled, subsample_size):
        self.X = X_tensor
        self.Y = Y_list_scaled 
        self.subsample_size = subsample_size
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        all_samples = self.Y[idx]
        indices = np.random.choice(len(all_samples), self.subsample_size, replace=False)
        batch_y = all_samples[indices]
        batch_y_clean = batch_y.astype(np.float32)
        return self.X[idx], torch.from_numpy(batch_y_clean)
    
def prepare_data(df, target_op='Sum'):
    all_features = [c for c in df.columns if c.startswith(('M1_', 'M2_', 'Cop_', 'Cross')) 
                    and not c.endswith('ID')]

    cat_cols = [c for c in all_features if 'Type' in c]
    num_cols = [c for c in all_features if 'Type' not in c]

    X_raw = df[all_features]
    Y_raw_list = df[target_op].values
    
    X_train_raw, X_test_raw, Y_train_raw, Y_test_raw = train_test_split(
        X_raw, Y_raw_list, test_size=0.1, random_state=42
    )

    pipeline = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(sparse_output = False), cat_cols)
        ],
        verbose_feature_names_out=False
    )
    
    X_train_processed = pipeline.fit_transform(X_train_raw)
    X_test_processed = pipeline.transform(X_test_raw)
    
    input_dim_final = X_train_processed.shape[1]

    all_y_train_values = np.concatenate(Y_train_raw)
    
    scaler_y = StandardScaler()
    scaler_y.fit(all_y_train_values.reshape(-1, 1))
    
    def transform_y_list(y_list_raw, scaler):
        y_scaled_list = []
        for y_arr in y_list_raw:
            y_trans = scaler.transform(y_arr.reshape(-1, 1)).flatten()
            y_scaled_list.append(y_trans)
        return np.array(y_scaled_list, dtype=object)

    Y_train_scaled = transform_y_list(Y_train_raw, scaler_y)
    Y_test_scaled = transform_y_list(Y_test_raw, scaler_y)

    return (torch.FloatTensor(X_train_processed), torch.FloatTensor(X_test_processed), 
            Y_train_scaled, Y_test_scaled, input_dim_final, pipeline, scaler_y)

def train_model(X_train, Y_train, input_dim, device):
    train_ds = AlgebraDataset(X_train, Y_train, SUBSAMPLE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    model = MDN(input_dim, HIDDEN_SIZE, N_GAUSSIANS, max_sigma=MAX_SIGMA).to(device)
    model.smart_init() 
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    print("Démarrage de l'entraînement...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            
            mean, std, weights = model(batch_x)
            
            mean = mean.unsqueeze(1)
            std = std.unsqueeze(1)
            weights = weights.unsqueeze(1)
            y_exp = batch_y.unsqueeze(2)
            
            dist = torch.distributions.Normal(mean, std)
            log_prob = torch.logsumexp(dist.log_prob(y_exp) + torch.log(weights + 1e-9), dim=2)
            loss = -torch.mean(log_prob)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()  
            
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1} / {EPOCHS} | Loss: {total_loss / len(train_loader):.4f}")
            
    return model

def evaluate_ks(model, X_tensor, Y_list_scaled, device):
    model.eval()
    ks_scores = []    
    for i in range(len(X_tensor)):
        x_in = X_tensor[i].unsqueeze(0).to(device)
        y_true_scaled = Y_list_scaled[i].astype(np.float64) 
        with torch.no_grad():
            mean, std, weights = model(x_in)
        m = mean.cpu().numpy().flatten()
        s = std.cpu().numpy().flatten()
        w = weights.cpu().numpy().flatten()
        m = m.astype(np.float64)
        s = s.astype(np.float64)
        w = w.astype(np.float64)
        cdf_theory = lambda v: gmm_cdf(v, w, m, s)
        d_statistic, _ = stats.kstest(y_true_scaled, cdf_theory)
        ks_scores.append(d_statistic)
        if (i+1) % 100 == 0:
            print(f"   Traitement {i+1}/{len(X_tensor)}...", end="\r")

    ks_scores = np.array(ks_scores)
    
    print(f"Min KS     : {np.min(ks_scores):.4f}")
    print(f"Max KS     : {np.max(ks_scores):.4f}")
    print(f"Moyenne KS : {np.mean(ks_scores):.4f}")
    print(f"Médiane KS : {np.median(ks_scores):.4f}")
    
    return ks_scores

if __name__ == "__main__":      
    if not os.path.exists(DATA_FILE):
        print(f"Erreur: {DATA_FILE} introuvable.")
        sys.exit()

    df = pd.read_pickle(DATA_FILE)    

    X_train, X_test, Y_train, Y_test, dim, sc_x, sc_y = prepare_data(df, OPERATION)

    print(f"Sauvegarde du pipeline features vers {PIPELINE_FILE}...")
    joblib.dump(sc_x, PIPELINE_FILE)
    print(f"Sauvegarde du scaler cible vers {SCALER_Y_FILE}...")
    joblib.dump(sc_y, SCALER_Y_FILE)
    
    device = torch.device("cpu") 
    if device.type == 'cpu' and torch.cuda.is_available(): 
        device = torch.device("cuda")
    print(f"Device: {device}")

    model = train_model(X_train, Y_train, dim, device)
            
    torch.save(model.state_dict(), OUTPUT_FILE)
    print("Modèle sauvegardé")
    
    evaluate_ks(model, X_test, Y_test, device)