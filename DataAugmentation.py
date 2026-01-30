import pandas as pd
import numpy as np
import itertools

INPUT_FILE = 'TestCaseNGBMerged.pkl'       
OUTPUT_FILE = 'TestCaseNGBMergedAugmented.pkl'   
MAX_COMPONENTS = 2                      

def apply_data_augmentation(df):
    """
    Applique les transformations polynomiales et les interactions croisées.
    """
    new_cols = {} 
    prefixes = ['M1', 'M2']
    for prefix in prefixes:
        #LES CARRÉS (P^2)
        for i in range(MAX_COMPONENTS):
            # Paramètre P1
            col_p1 = f"{prefix}_C{i}_P1"
            if col_p1 in df.columns:
                new_cols[f"{col_p1}_Sq"] = df[col_p1] ** 2
            
            # Paramètre P2
            col_p2 = f"{prefix}_C{i}_P2"
            if col_p2 in df.columns:
                new_cols[f"{col_p2}_Sq"] = df[col_p2] ** 2

        #Composante i * Composante j d'une même variable
        for i, j in itertools.combinations(range(MAX_COMPONENTS), 2):
            # P1
            col_i_p1 = f"{prefix}_C{i}_P1"
            col_j_p1 = f"{prefix}_C{j}_P1"
            if col_i_p1 in df.columns and col_j_p1 in df.columns:
                new_cols[f"{prefix}_C{i}_C{j}_P1_Inter"] = df[col_i_p1] * df[col_j_p1]
            
            # P2
            col_i_p2 = f"{prefix}_C{i}_P2"
            col_j_p2 = f"{prefix}_C{j}_P2"
            if col_i_p2 in df.columns and col_j_p2 in df.columns:
                new_cols[f"{prefix}_C{i}_C{j}_P2_Inter"] = df[col_i_p2] * df[col_j_p2]


    #Croisement X1 * X2
    # On croise chaque composante de M1 avec chaque composante de M2
    
    for i in range(MAX_COMPONENTS):     # Pour chaque composante de M1
        for j in range(MAX_COMPONENTS): # Pour chaque composante de M2
            
            #M1_Ci_P1 * M2_Cj_P1
            col_m1_p1 = f"M1_C{i}_P1"
            col_m2_p1 = f"M2_C{j}_P1"
            
            if col_m1_p1 in df.columns and col_m2_p1 in df.columns:
                new_name = f"Cross_M1C{i}_M2C{j}_P1"
                new_cols[new_name] = df[col_m1_p1] * df[col_m2_p1]

            #M1_Ci_P2 * M2_Cj_P2
            col_m1_p2 = f"M1_C{i}_P2"
            col_m2_p2 = f"M2_C{j}_P2"
            
            if col_m1_p2 in df.columns and col_m2_p2 in df.columns:
                #Cross_M1C0_M2C0_P2
                new_name = f"Cross_M1C{i}_M2C{j}_P2"
                new_cols[new_name] = df[col_m1_p2] * df[col_m2_p2]

    df_aug = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
    
    print(f"Colonnes ajoutées : {len(new_cols)}")
    print(f"Colonnes finales  : {len(df_aug.columns)}")
    
    cross_cols = [c for c in new_cols.keys() if "Cross" in c]
    print(f"\nExemple de colonnes croisées (Total {len(cross_cols)}) :")
    print(cross_cols[:4])
    
    return df_aug

if __name__ == "__main__":      
    df = pd.read_pickle(INPUT_FILE)
    df_augmented = apply_data_augmentation(df)
    df_augmented.to_pickle(OUTPUT_FILE)
    print("Terminé")