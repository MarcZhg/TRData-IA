import sys
import os
import numpy as np
import pandas as pd
from scipy.stats import norm, kstest
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
import joblib
from ModelMDN import MDN, gmm_cdf

DATA_FILE = 'TestCaseFirstRNGMergedAugmented.pkl'
MODEL_FILE = 'TestCaseTLRNGMergedAugmentedGELU.pth'
PIPELINE_FILE = 'PipelineTLRNGMergedAugmentedGELU.save'
SCALER_Y_FILE = 'ScalerTLRNGMergedAugmentedGELU.save'

OPERATION = 'Sum' 
HIDDEN_SIZE = 256  
N_GAUSSIANS = 4    
MAX_SIGMA = 1.0   
MAX_COMPONENTS = 2

def prepare_data(df, target_op = 'Sum'):
    all_features = [c for c in df.columns if c.startswith(('M1_', 'M2_', 'Cop_', 'Cross')) 
                    and not c.endswith('ID')]    

    X_raw_features = df[all_features]
    Y_raw_list = df[target_op].values
    
    X1_raw_list = df['X1'].values
    X2_raw_list = df['X2'].values

    X_train_raw, X_test_raw, Y_train, Y_test, X1_train, X1_test, X2_train, X2_test = train_test_split(
        X_raw_features, Y_raw_list, X1_raw_list, X2_raw_list, test_size=0.1, random_state=42
    )

    print(f"Chargement du pipeline features depuis {PIPELINE_FILE}...")
    pipeline = joblib.load(PIPELINE_FILE)
    
    print(f"Chargement du scaler cible depuis {SCALER_Y_FILE}...")
    scaler_y = joblib.load(SCALER_Y_FILE)
    
    X_train_proc = pipeline.transform(X_train_raw)
    X_test_proc = pipeline.transform(X_test_raw)
    
    return (X_train_proc, X_test_proc, 
            Y_train, Y_test, 
            X1_train, X1_test, 
            X2_train, X2_test,
            pipeline, scaler_y, X_train_proc.shape[1], X_train_raw, X_test_raw)

def component_legend(row, prefix):
    """
    Legendes pour X1 et X2
    """
    lines = []
    for i in range(MAX_COMPONENTS):
        w_col = f"{prefix}_C{i}_W"
        w = row[w_col]
        t = row[f"{prefix}_C{i}_Type"] # 0.0 = Normal, 1.0 = Gamma, 2.0 = Beta
        p1 = row[f"{prefix}_C{i}_P1"]
        p2 = row[f"{prefix}_C{i}_P2"]

        if t == 0.0: 
            esperance = p1
            variance = p2 ** 2
            lines.append(f"C{i} (Norm) {w:.0%}:\n  E={esperance:.2f}\n  Var={variance:.2f}") 
        elif t == 1.0: 
            if p1 >= 1:
                mode = (p1 - 1) * p2
            else:
                mode = 0.0
            variance = p1 * (p2 ** 2)
            lines.append(f"C{i} (Gam) {w:.0%}:\n  Mode={mode:.2f}\n  Var={variance:.2f}")

    return "\n".join(lines)

def create_figure(model, X_tensor, Y_raw, X1_raw, X2_raw, index, dataset_type, device, scaler_y, X_raw_df):
    model.eval()
    
    x_in = torch.FloatTensor(X_tensor[index]).unsqueeze(0).to(device)
    y_true = Y_raw[index].astype(float)
    x1_data = X1_raw[index].astype(float)
    x2_data = X2_raw[index].astype(float)

    params_row = X_raw_df.iloc[index]

    with torch.no_grad():
        mean_norm, std_norm, weights = model(x_in)
        
    m_norm = mean_norm.cpu().numpy().flatten()
    s_norm = std_norm.cpu().numpy().flatten()
    w = weights.cpu().numpy().flatten()
    
    y_mean = scaler_y.mean_[0]
    y_scale = scaler_y.scale_[0]
    
    m_real = m_norm * y_scale + y_mean
    s_real = s_norm * y_scale
    
    cdf_func = lambda v: gmm_cdf(v, w, m_real, s_real)
    ks_stat, p_value = kstest(y_true, cdf_func)
    
    min_v, max_v = np.min(y_true), np.max(y_true)
    span = max_v - min_v if max_v != min_v else 1.0
    x_grid = np.linspace(min_v - span*0.5, max_v + span*0.5, 1000)
    
    pdf = np.zeros_like(x_grid)
    for i in range(len(w)):
        pdf += w[i] * norm.pdf(x_grid, loc=m_real[i], scale=s_real[i])

    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(f"{dataset_type} Sample #{index} | Operation: {OPERATION}", fontsize=14, fontweight='bold')
    
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 2.5], hspace=0.3)

    #Figure 1
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(x1_data, bins=40, density=True, color='tab:green', alpha=0.6, edgecolor='black', linewidth=0.5)
    ax1.set_title("Input X1", fontsize=10, fontweight='bold', color='darkgreen')
    ax1.grid(True, alpha=0.2)
    
    #Legende 1
    legend_text_x1 = component_legend(params_row, 'M1')
    ax1.text(0.95, 0.95, legend_text_x1, transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    #Figure 2
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(x2_data, bins=40, density=True, color='tab:orange', alpha=0.6, edgecolor='black', linewidth=0.5)
    ax2.set_title("Input X2", fontsize=10, fontweight='bold', color='chocolate')
    ax2.grid(True, alpha=0.2)

    #Legende 2
    legend_text_x2 = component_legend(params_row, 'M2')
    ax2.text(0.95, 0.95, legend_text_x2, transform=ax2.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    #Figure 3
    ax3 = fig.add_subplot(gs[1, :])
    
    ax3.hist(y_true, bins=60, density=True, alpha=0.3, color='gray', label='Monte Carlo (Truth)')
    ax3.plot(x_grid, pdf, color='tab:blue' if dataset_type=='TRAIN' else 'tab:red', 
             linewidth=3, label='MDN Prediction')
    
    ks_color = 'green' if ks_stat < 0.05 else ('orange' if ks_stat < 0.10 else 'red')
    
    info_text = (
        f"KS Score: {ks_stat:.4f}\n"
        f"Weights: {np.round(w, 2)}"
    )
    
    ax3.text(0.02, 0.95, info_text, transform=ax3.transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=ks_color))

    ax3.set_title(f"Predicted Distribution vs True Distribution", fontsize=12)
    ax3.set_xlabel("Value")
    ax3.set_ylabel("Density")
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    if OPERATION == 'Prod' or OPERATION == 'Ratio':
        p01, p99 = np.percentile(y_true, [0.01, 99.99]) #Surtout utile pour les produits
        margin = (p99 - p01) * 0.4
        ax3.set_xlim(p01 - margin, p99 + margin)
        
    print(f"   -> Graphe généré ({dataset_type} #{index}) | KS={ks_stat:.4f}")

if __name__ == "__main__":        
    df = pd.read_pickle(DATA_FILE)
    
    (X_train, X_test, 
     Y_train, Y_test, 
     X1_train, X1_test, 
     X2_train, X2_test,
     pipeline, scaler_y, input_dim,
     X_train_raw, X_test_raw) = prepare_data(df, OPERATION)
    
    print(f"Dimension Input: {input_dim}")

    device = torch.device("cpu")
    model = MDN(input_dim=input_dim, hidden_size=HIDDEN_SIZE, k=N_GAUSSIANS, max_sigma=MAX_SIGMA)
    
    if os.path.exists(MODEL_FILE):
        try:
            model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
            print(f">>> Modèle {MODEL_FILE} chargé.")
        except Exception as e:
            print(f"ERREUR : {e}")
            sys.exit()
    else:
        print(f"ERREUR : {MODEL_FILE} introuvable.")
        sys.exit()

    n_train = min(0, len(X_train))
    n_test = min(25, len(X_test))
    
    indices_train = np.random.choice(len(X_train), n_train, replace=False)
    indices_test = np.random.choice(len(X_test), n_test, replace=False)

    print(f"\n>>> Génération de {n_train} graphes Train et {n_test} graphes Test...")
    
    for idx in indices_train:
        create_figure(model, X_train, Y_train, X1_train, X2_train, idx, "TRAIN", device, scaler_y, X_train_raw)
        
    for idx in indices_test:
        create_figure(model, X_test, Y_test, X1_test, X2_test, idx, "TEST", device, scaler_y, X_test_raw)

    print("\n>>> Terminé.")
    plt.show()