import numpy as np
import scipy as sp
from scipy.stats import ncx2, norm
from scipy.optimize import brentq

# =====================================================================================================
# USER DEFINED PARAMETERS
# =====================================================================================================

# --- NMAC Definition (all lengths in meters) ---------------------------------------------------------
R = 30                  # hard-body radius                             
nmac_sigma = 300        # uncertainty of the object at TCA            
nmac_pc = 1e-4          # Pc that defines an NMAC                      
mitigation_pc = 3.2e-06 # Pc a burn should push the miss below         

# --- Define States -----------------------------------------------------------------------------------
TAU_MAX_DAYS = 7        # longest lead time in the table, days       
TAU_STEPS = 21          # number of steps (step = TAU_MAX_DAYS/TAU_STEPS, 21 -> 8 h)
M_MAX = 3000            # m grid runs from -M_MAX to +M_MAX, m        
M_STEPS = 30            # number of m intervals (30 -> 200 m spacing)  
SIGMA_MIN = 50          # sigma at tau = 0, m                         
SIGMA_MAX = 1500        # sigma at tau = TAU_MAX_DAYS, m              

tau = np.linspace(0, TAU_MAX_DAYS, TAU_STEPS + 1)
m = np.linspace(-M_MAX, M_MAX, M_STEPS + 1)
f = np.array([0,1])
sigma = np.linspace(SIGMA_MIN, SIGMA_MAX, len(tau)) # how well your state knows where you are relative to d_NMAC

# --- Penalties ---------------------------------------------------------------------------------------
nmac_penalty = 100      # cost of an NMAC                              
burn_factor = 0.25      # what percent of the nmac penalty does the burn cost?   

# --- Burn transition function (g) --------------------------------------------------------------------
DV = 0.01               # m/s                            
K_LEVER = 3.0           # along-track drift ~ K_LEVER * DV * t (1.0 = literal DV*t)   
GEOM = 1.0              # projection into the encounter plane, cos(psi/2); 1.0 = ignore   
SEC_PER_DAY = 86400.0   # tau is in days, g() needs seconds           

# --- Export to the test file --------------------------------------------------------------------------
OUT_FILE = "policy_table.npz"   # file the PolicyTable is saved to   
NMAC_SIM_DIR = "."      # folder that contains the nmac_sim package    
M_UNIT_KM = 0.001       # m grid is in meters = 0.001 km            

def pc(d, sigma, R):
    ''' Probability of Collision calculation using CDF'''
    return ncx2.cdf((R / sigma) ** 2, df=2, nc=(d / sigma) ** 2)


def miss_at_pc(sigma, R, pc_threshold):
    """Miss distance d at which Pc equals pc_threshold. Returns nan if Pc never
    reaches the threshold (sigma too large for this R)."""
    if pc(0.0, sigma, R) < pc_threshold:
        return float("nan")
    return brentq(lambda d: pc(d, sigma, R) - pc_threshold, 0.0, 50.0 * sigma)

# NMAC distances (uses R, nmac_sigma, nmac_pc, mitigation_pc)
nmac_d = miss_at_pc(nmac_sigma, R, pc_threshold=nmac_pc)          # in m
print("d for TCA: ", nmac_d)
mitigation_d = miss_at_pc(nmac_sigma, R, pc_threshold=mitigation_pc)
print("d for mitigation: ", mitigation_d)

# where S = [T,m,f]
n_tau, n_m, n_f = len(tau), len(m), len(f)
shape = (n_tau, n_m, n_f)

def sid(i, j, k):
    """Flat state index for (tau index, m index, f index)."""
    return np.ravel_multi_index((i, j, k), shape)

# Define Actions
A = ["R","N","P"] # Retrograde burn, No action, Prograde burn
nA = len(A)
iR, iN, iP = A.index("R"), A.index("N"), A.index("P")

# Define J0 Vector (uses nmac_penalty, nmac_d, sigma[0] = SIGMA_MIN)
S_l = len(tau) * len(m) * len(f) # Total number of states
J0 = np.zeros(S_l)
for j in range(n_m):
    # probability the TRUE miss is inside +/- nmac_d, given the estimate m[j] and sigma at tau = 0
    p_nmac = norm.cdf((nmac_d - m[j]) / sigma[0]) - norm.cdf((-nmac_d - m[j]) / sigma[0])
    for k in range(n_f):
        # FIX: only the tau index 0 rows (tau = 0) get a terminal cost; same value for f=0 and f=1
        J0[sid(0, j, k)] = nmac_penalty * p_nmac

# Define Burn Cost function (C) (uses nmac_penalty, burn_factor)
burn_penalty = nmac_penalty * burn_factor
C = np.zeros([S_l, len(A)])
C[:, iR] = burn_penalty
C[:, iP] = burn_penalty

# (uses K_LEVER, GEOM, DV, SEC_PER_DAY)
def g(action, tau_days):
    """Shift of the estimated miss (m) from a burn taken tau_days before TCA.
    action: +1 prograde, -1 retrograde."""
    return action * K_LEVER * GEOM * DV * tau_days * SEC_PER_DAY

# Discretise a Gaussian onto the m bins: bin edges are midpoints between grid points,
# the first bin extends to -inf and the last to +inf (tails land in the edge bins)
edges = np.concatenate(([-np.inf], 0.5 * (m[:-1] + m[1:]), [np.inf]))

def bin_probs(center, sd):
    """Probability that X ~ Normal(center, sd) lands in each m-bin (sums to 1)."""
    sd = max(sd, 1e-6)
    return np.diff(norm.cdf((edges - center) / sd))

# Define Transition matrices, one per action, in the order of A: T[a][from_state, to_state]
T = np.zeros((nA, S_l, S_l))
allowed = np.zeros((nA, n_tau, n_m, n_f), bool)   # which (state, action) pairs are legal
jj = np.arange(n_m)

for i in range(1, n_tau):                  # tau index 0 is terminal: no outgoing transitions
    sd = sigma[i - 1]                      # sigma at the NEXT state's tau
    for j in range(n_m):
        for k in range(n_f):               # no action: f stays as it is (f=1 rows keep evolving after a burn)
            T[iN, sid(i, j, k), sid(i - 1, jj, k)] = bin_probs(m[j], sd)
            allowed[iN, i, j, k] = True
        for a, ia in ((+1, iP), (-1, iR)): # burns: only from f = 0, land in f = 1
            T[ia, sid(i, j, 0), sid(i - 1, jj, 1)] = bin_probs(m[j] + g(a, tau[i]), sd)
            allowed[ia, i, j, 0] = True

# checks: legal rows are probability distributions, illegal rows are empty
for ia in range(nA):
    rows = T[ia].sum(axis=1)
    ok = allowed[ia].ravel()
    assert np.allclose(rows[ok], 1.0) and np.allclose(rows[~ok], 0.0), A[ia]

# Generate optimal policy through backwards-induction
pi = np.zeros(shape, dtype=int)     # lookup table: pi[tau idx, m idx, f idx] = index into A (R=0, N=1, P=2)
J_table = np.zeros(shape)           # optimal cost-to-go for each state, same layout (handy for checking)
term = np.zeros(shape, bool)
term[0] = True                      # tau index 0 rows: terminal, no decision to make
term = term.ravel()
J_table[0] = J0.reshape(shape)[0]

J_prev = J0.copy()                  # J_{k-1}, one value per state
Q = np.zeros([S_l, nA])

for k in range(1, n_tau):           # J0 was stage 0, so stages 1 ... n_tau-1
    for ia in range(nA):            
        Q[:, ia] = C[:, ia] + T[ia] @ J_prev   # cost of taking action ia in every state, then acting optimally
        Q[~allowed[ia].ravel(), ia] = np.inf   # illegal actions are infinitely expensive
    best = np.argmin(Q, axis=1)                # index of the cheapest action, per state (after Q is complete)
    J_k = Q[np.arange(S_l), best]              # J_k is a vector of length S_l, one cost per state
    J_k[term] = J0[term]                       # tau = 0 rows have no legal action (inf); keep their terminal cost so inf never reaches the next matmul (0*inf = nan)
    pi[k] = best.reshape(shape)[k]             # keep only the layer with tau index k
    J_table[k] = J_k.reshape(shape)[k]
    J_prev = J_k                               # once per stage, after the minimisation

assert np.isfinite(J_table).all()

# print at the policy for f = 0: rows are tau (nearest TCA first), columns are m from -M_MAX to +M_MAX
sym = {"R": "-", "N": ".", "P": "+"}   # - retrograde, . no action, + prograde
for i in range(1, n_tau):
    print("tau = %4.2f d  " % tau[i] + "".join(sym[A[pi[i, j, 0]]] for j in range(n_m)))


# ---- Export the policy to the test harness (nmac_sim) (uses OUT_FILE, NMAC_SIM_DIR, DV, SEC_PER_DAY, M_UNIT_KM) ----
# The harness package must be importable: run this script from the folder that contains the
# "nmac_sim" package folder, or set NMAC_SIM_DIR (top of the script) to that folder.
import sys
sys.path.insert(0, NMAC_SIM_DIR)
from nmac_sim.policy import ActionSet, PolicyTable

# the harness wants action 0 to be the zero burn; dv = (radial, along-track, normal) in m/s
h_names = ["none", "retrograde", "prograde"]
h_dv = [[0, 0, 0], [0, -DV, 0], [0, +DV, 0]]
to_h = np.zeros(nA, dtype=int)             # your action index (into A) -> harness action index
to_h[iN], to_h[iR], to_h[iP] = 0, 1, 2

table = PolicyTable(
    policy=to_h[pi[1:]],                   # drop tau index 0: it is terminal, there is no decision there
    axes=("tau", "m", "f"),                # no sigma axis: sigma depends only on tau in this model
    grids=dict(tau=tau[1:], m=m, f=f.astype(float)),
    actions=ActionSet(h_names, h_dv),
    units=dict(tau_unit_s=SEC_PER_DAY, m_unit_km=M_UNIT_KM, sigma_unit_km=1.0),   # tau in days, m in meters
    meta=dict(note="AXAS-Space.py backward induction"),
)
table.save(OUT_FILE)
print("saved " + OUT_FILE + ", policy shape", table.policy.shape)
