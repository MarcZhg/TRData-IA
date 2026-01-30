import numpy as np
import pandas as pd
from scipy import stats, special
from sklearn.mixture import GaussianMixture
import itertools
from typing import List, Tuple, Dict, Any
from joblib import Parallel, delayed

N_MARGINAL_POOL = 10
N_COPULA_POOL = 2
N_SAMPLES = 5000
MAX_COMPONENTS = 2 
N_JOBS = -1 

OUTPUT_FILE = 'test.pkl'

PARAM_BOUNDS = {
    'Normal': {'mean_range': (15, 60.0), 'std_range': (0.1, 7.0)},
    'Gamma': {'shape_range': (40, 60.0), 'scale_range': (0.5, 1.5)},
    'Beta': {'alpha_range': (0.1, 10.0), 'beta_range': (0.1, 10.0)}
}
COPULA_BOUNDS = {'rho_range': (-0.95, 0.95), 'nu_range': (2.5, 30.0)}

DIST_MAP_INT = {'Normal': 0, 'Gamma': 1, 'Beta': 2}

def flatten_params(params, prefix, max_comp=MAX_COMPONENTS):
    """
    Transforme la liste de params en dictionnaire plat.
    ---
    params : liste de tuples [(poids, nom, p1, p2), ...]
    prefix : string 'M1' ou 'M2' pour le nom des colonnes
    max_comp : int 
    """
    flat_data = {}
    sorted_params = sorted(params, key=lambda x: x[0], reverse=True)
    
    for i in range(max_comp):
        k_w = f"{prefix}_C{i}_W"
        k_t = f"{prefix}_C{i}_Type"
        k_p1 = f"{prefix}_C{i}_P1"
        k_p2 = f"{prefix}_C{i}_P2"
        
        if i < len(sorted_params):
            w, name, p1, p2 = sorted_params[i]
            flat_data[k_w] = float(w)
            flat_data[k_t] = float(DIST_MAP_INT.get(name, 0)) 
            flat_data[k_p1] = float(p1)
            flat_data[k_p2] = float(p2)
        else:
            flat_data[k_w] = 0.0
            flat_data[k_t] = 0.0
            flat_data[k_p1] = 0.0
            flat_data[k_p2] = 0.0
    return flat_data

def flatten_copula(params, prefix='Cop', max_comp=MAX_COMPONENTS):
    """
    Transforme la liste de params en dictionnaire plat.
    ---
    params : liste de tuples [(poids, nom, p1, p2), ...]
    prefix : string 'M1' ou 'M2' pour le nom des colonnes
    max_comp : int 
    """
    flat_data = {}
    sorted_params = sorted(params, key=lambda x: x[0], reverse=True)
    
    for i in range(max_comp):
        k_w = f"{prefix}_C{i}_W"
        k_rho = f"{prefix}_C{i}_Rho"
        k_nu = f"{prefix}_C{i}_Nu"
        
        if i < len(sorted_params):
            w, rho, nu = sorted_params[i]
            flat_data[k_w] = float(w)
            flat_data[k_rho] = float(rho)
            flat_data[k_nu] = float(nu)
        else:
            flat_data[k_w] = 0.0
            flat_data[k_rho] = 0.0
            flat_data[k_nu] = 0.0
    return flat_data

MarginalModel = List[Tuple[float, str, float, float]]
CopulaModel = List[Tuple[float, float, float]]

class FastMixtureSampler:
    def __init__(self, model: MarginalModel, grid_size=2000):
        self.model = model
        self.grid_size = grid_size
        self.x_grid, self.cdf_grid = self._precompute_cdf_grid()

    def _precompute_cdf_grid(self):
        """
        Construit la CDF du mélange
        Détermine les bornes min/max en fonction du support des distributions (Normal, Gamma, Beta).
        Crée une grille de points X.
        Calcule la somme pondérée des CDF de chaque composant sur cette grille.
        """
        min_vals, max_vals = [], []
        for _, name, p1, p2 in self.model:
            if name == 'Normal':
                min_vals.append(p1 - 6*p2)
                max_vals.append(p1 + 6*p2)
            elif name == 'Gamma':
                min_vals.append(max(0, (p1*p2) - 6*(np.sqrt(p1)*p2)))
                max_vals.append((p1*p2) + 6*(np.sqrt(p1)*p2) + 10)
            elif name == 'Beta':
                min_vals.append(0.0)
                max_vals.append(1.0)
        
        low_bound = min(min_vals)
        if any(m[1] in ['Gamma', 'Beta'] for m in self.model):
            low_bound = max(0.0, low_bound)
        high_bound = max(max_vals)
        if all(m[1] == 'Beta' for m in self.model):
            high_bound = min(1.0, high_bound)

        x = np.linspace(low_bound, high_bound, self.grid_size)
        cdf = np.zeros_like(x)
        total_weight = sum(c[0] for c in self.model)
        
        for weight, name, p1, p2 in self.model:
            w = weight / total_weight
            if name == 'Normal':
                cdf += w * 0.5 * (1 + special.erf((x - p1) / (p2 * np.sqrt(2))))
            elif name == 'Gamma':
                cdf += w * special.gammainc(p1, x / p2)
            elif name == 'Beta':
                x_clipped = np.clip(x, 0.0, 1.0)
                cdf += w * special.betainc(p1, p2, x_clipped)
        return x, np.clip(cdf, 0.0, 1.0)

    def ppf(self, q: np.ndarray) -> np.ndarray:
        """
        Fonction Point Percentile (Inverse de la CDF).
        Transforme des probabilités uniformes en valeurs réelles par interpolation linéaire sur la grille.
        """
        return np.interp(q, self.cdf_grid, self.x_grid)

def generate_marginal() -> MarginalModel:
    """
    Génère une config aléatoire
    Renvoie une liste de tuples de la forme (poids, nom, p1, p2)
    """
    n_components = np.random.randint(1, MAX_COMPONENTS + 1)
    weights = np.random.dirichlet(np.ones(n_components))
    # n_components = 2
    # weights = [] 
    # weights1 = np.random.uniform(0.3, 0.7)
    # weights2 = 1 - weights1
    # weights.append(weights1)
    # weights.append(weights2)
    model = []
    dist_choices = ['Normal', 'Gamma', 'Beta']
    for w in weights:
        dist_name = np.random.choice(dist_choices)
        bounds = PARAM_BOUNDS[dist_name]
        if dist_name == 'Normal':
            p1 = np.random.uniform(*bounds['mean_range'])
            p2 = np.random.uniform(*bounds['std_range'])
        elif dist_name == 'Gamma':
            p1 = np.random.uniform(*bounds['shape_range'])
            p2 = np.random.uniform(*bounds['scale_range'])
        elif dist_name == 'Beta':
            p1 = np.random.uniform(*bounds['alpha_range'])
            p2 = np.random.uniform(*bounds['beta_range'])
        model.append((float(w), dist_name, float(p1), float(p2)))
    return model

def generate_copula() -> CopulaModel:
    """
    Génère une config aléatoire pour mélange de copules de Student
    """
    n_components = np.random.randint(1, MAX_COMPONENTS + 1)
    weights = np.random.dirichlet(np.ones(n_components))
    copula_model = []
    for w in weights:
        rho = np.random.uniform(*COPULA_BOUNDS['rho_range'])
        nu = np.random.uniform(*COPULA_BOUNDS['nu_range'])
        copula_model.append((float(w), float(rho), float(nu)))
    return copula_model

def fit_distribution(data: np.ndarray, op_type: str) -> List:
    """
    Ajuste une distribution analytique sur les données résultantes (Sum, Prod, etc.).
    data: array numpy les points de données bruts.
    op_type: string le type d'opération ('Sum', 'Prod', 'Ratio', 'Sub').
    Retourne une list de paramètres ajustés (Student pour ratio et GMM pour le reste).
    """
    data = data[np.isfinite(data)]

    if op_type == 'Ratio':
        params = stats.t.fit(data)
        return [('Student', params[0], params[1], params[2])]
    else:
        data = data.reshape(-1, 1)
        gmm = GaussianMixture(n_components=4, covariance_type='diag', 
                                max_iter=100, n_init=1, random_state=42)
        gmm.fit(data)
        return list(zip(
                gmm.weights_.flatten(), 
                gmm.means_.flatten(), 
                np.sqrt(gmm.covariances_.flatten())
        ))


def process_single_model_pipeline(counter, m1_config, m2_config, cop_config):
    """
    Simulation complète pour une combinaison de modèles (Marginales + Copule).
    """
    m1_id, m1_model = m1_config['id'], m1_config['model']
    m2_id, m2_model = m2_config['id'], m2_config['model']
    cop_id, cop_model = cop_config['id'], cop_config['model']
    
    weights_cop = np.array([c[0] for c in cop_model])
    weights_cop /= weights_cop.sum() #Pour etre sur que la somme est 1 (sinon ValueError: sum > 1.0)
    U, V = np.zeros(N_SAMPLES), np.zeros(N_SAMPLES)
    counts = np.random.multinomial(N_SAMPLES, weights_cop) #Renvoie une liste de taile MAX_COMPONENTS
    current_idx = 0
    for idx, count in enumerate(counts):
        if count == 0: #On passe si on a tire 0 point pour le poids i
            continue
        _, rho, nu = cop_model[idx]
        t_rvs = stats.multivariate_t.rvs(shape=[[1, rho],[rho, 1]], df = nu, size = count)
        #Donne une matrice de taille (count, 2)
        if count == 1: #Quand count = 1, scipy donne t_rvs sous forme d'un 1D array
            t_rvs = t_rvs.reshape(1, 2)
        U[current_idx:current_idx+count] = stats.t.cdf(t_rvs[:, 0], df=nu)
        V[current_idx:current_idx+count] = stats.t.cdf(t_rvs[:, 1], df=nu)
        current_idx += count

    sampler1 = FastMixtureSampler(m1_model)
    sampler2 = FastMixtureSampler(m2_model) 
    X1 = sampler1.ppf(U) #Vraies valeurs (en passant par l'inverse de la CDF)
    X2 = sampler2.ppf(V)
    
    if np.isnan(X1).any() or np.isnan(X2).any(): #Si valeur infinie, div par zero,...
        return None

    Sum = X1 + X2
    Sub = X1 - X2
    Prod = X1 * X2
    with np.errstate(divide = 'ignore', invalid = 'ignore'): #On gere les erreurs de division
        Ratio = X1 / X2
        Ratio_clean = Ratio[np.isfinite(Ratio)]

    results = {
        'ID': counter,
        'M1_ID': m1_id,
        'M2_ID': m2_id,
        'Cop_ID': cop_id
    }
    
    results.update(flatten_params(m1_model, 'M1'))
    results.update(flatten_params(m2_model, 'M2'))
    results.update(flatten_copula(cop_model, 'Cop'))
    
    results['X1'] = X1
    results['X2'] = X2
    results['Sum'] = Sum
    results['Sub'] = Sub
    results['Prod'] = Prod
    results['Ratio'] = Ratio

    results['Sum_Fit'] = fit_distribution(Sum, 'Sum')
    results['Sub_Fit'] = fit_distribution(Sub, 'Sub')
    results['Prod_Fit'] = fit_distribution(Prod, 'Prod')
    results['Ratio_Fit'] = fit_distribution(Ratio_clean, 'Ratio')

    return results

def generate_dataset() -> pd.DataFrame:
    """
    Génère le dataset complet en créant des pools de modèles et en les combinant tous entre eux.
    """ 
    marginal_pool = [{'id': i, 'model': generate_marginal()} for i in range(N_MARGINAL_POOL)]
    copula_pool = [{'id': i, 'model': generate_copula()} for i in range(N_COPULA_POOL)]
    
    tasks = []
    counter = 0
    for m1, m2, cop in itertools.product(marginal_pool, marginal_pool, copula_pool):
        counter += 1
        tasks.append((counter, m1, m2, cop))
        
    results = Parallel(n_jobs=N_JOBS)(
        delayed(process_single_model_pipeline)(c, m1, m2, cop) for c, m1, m2, cop in tasks
    )
    
    valid_results = [r for r in results if r is not None]
    
    return pd.DataFrame(valid_results)

if __name__ == '__main__':
    df = generate_dataset()
    df.to_pickle(OUTPUT_FILE)
    print(f"Terminé. {len(df)} modèles générés.")
