#!/usr/bin/env python3
"""
Quant-Sim v1.0.0 — Full Test Run (v2 — fixed)
================================================
Scenario: A binary contract on whether AAPL closes above $200 in 30 days.
Current price: $195 | Strike: $200 | Volatility: 20% | Drift: 8%

We run ALL five modules and compare results.
"""
import numpy as np
from scipy.stats import norm, t as t_dist
from scipy.special import expit, logit
import time

np.random.seed(42)
DIVIDER = "=" * 72

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MODULE 1: CRUDE MONTE CARLO                                       ║
# ╚══════════════════════════════════════════════════════════════════════╝
print(DIVIDER)
print("MODULE 1: CRUDE MONTE CARLO (Binary Contract)")
print(DIVIDER)

S0, K, mu, sigma, T = 195.0, 200.0, 0.08, 0.20, 30/365
N_paths = 200_000

t0 = time.time()
Z = np.random.standard_normal(N_paths)
S_T = S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
payoffs = (S_T > K).astype(float)

p_crude = payoffs.mean()
se_crude = np.sqrt(p_crude * (1 - p_crude) / N_paths)
ci_crude = (p_crude - 1.96 * se_crude, p_crude + 1.96 * se_crude)
t_crude = time.time() - t0

# Black-Scholes closed-form for validation
d2 = (np.log(S0/K) + (mu - 0.5*sigma**2)*T) / (sigma * np.sqrt(T))
p_exact = norm.cdf(d2)

# Brier score (treat closed-form as "truth")
brier = (p_crude - p_exact)**2

print(f"Assumption:    GBM with constant vol, lognormal returns")
print(f"Parameters:    S0=${S0}, K=${K}, μ={mu}, σ={sigma}, T={T*365:.0f}d")
print(f"N_paths:       {N_paths:,}")
print(f"")
print(f"MC Estimate:   {p_crude:.6f}")
print(f"Std Error:     {se_crude:.6f}")
print(f"95% CI:        ({ci_crude[0]:.6f}, {ci_crude[1]:.6f})")
print(f"BS Exact:      {p_exact:.6f}")
print(f"Brier Score:   {brier:.8f}")
print(f"Runtime:       {t_crude*1000:.1f}ms")
print(f"Convergence:   O(N^{{-1/2}}) → SE ∝ 1/√{N_paths:,} = {1/np.sqrt(N_paths):.6f}")
print()

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MODULE 2: VARIANCE REDUCTION (3 techniques)                       ║
# ╚══════════════════════════════════════════════════════════════════════╝
print(DIVIDER)
print("MODULE 2: VARIANCE REDUCTION")
print(DIVIDER)

# --- 2a. Antithetic Variates ---
t0 = time.time()
N_half = N_paths // 2
Z_av = np.random.standard_normal(N_half)
S_pos = S0 * np.exp((mu - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z_av)
S_neg = S0 * np.exp((mu - 0.5*sigma**2)*T + sigma*np.sqrt(T)*(-Z_av))
paired = ((S_pos > K).astype(float) + (S_neg > K).astype(float)) / 2
p_av = paired.mean()
se_av = paired.std() / np.sqrt(N_half)
t_av = time.time() - t0

# --- 2b. Stratified Sampling (FIXED: proper pooled SE) ---
t0 = time.time()
J = 20
n_per = N_paths // J
strat_means = []
strat_vars = []

for j in range(J):
    U = np.random.uniform(j/J, (j+1)/J, n_per)
    Z_s = norm.ppf(U)
    S_T_s = S0 * np.exp((mu - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z_s)
    hits = (S_T_s > K).astype(float)
    strat_means.append(hits.mean())
    strat_vars.append(hits.var())

p_strat = np.mean(strat_means)
# Pooled variance: average of within-stratum variances / n_per, then average over strata
se_strat = np.sqrt(np.mean(strat_vars) / n_per)
t_strat = time.time() - t0

# --- 2c. Importance Sampling (rare event: 20% crash in 5 days) ---
t0 = time.time()
S0_crash = 5000.0
K_crash_pct = 0.20
K_crash = S0_crash * (1 - K_crash_pct)
sigma_crash = 0.15
T_crash = 5/252
mu_orig = -0.5 * sigma_crash**2

# Tilt mean to center of rare event region
log_thresh = np.log(K_crash / S0_crash)
mu_tilt = (log_thresh - 0.5 * sigma_crash * np.sqrt(T_crash)) / T_crash

Z_is = np.random.standard_normal(N_paths)

# Under tilted measure
log_ret_tilt = mu_tilt * T_crash + sigma_crash * np.sqrt(T_crash) * Z_is
S_T_is = S0_crash * np.exp(log_ret_tilt)

# Likelihood ratio: p_original(x) / p_tilted(x)
# Both are normal with same variance, different means
mean_orig = mu_orig * T_crash
mean_tilt = mu_tilt * T_crash
var_t = (sigma_crash * np.sqrt(T_crash))**2

log_LR = (-0.5 * (log_ret_tilt - mean_orig)**2 / var_t
           + 0.5 * (log_ret_tilt - mean_tilt)**2 / var_t)
LR = np.exp(log_LR)

is_payoffs = (S_T_is < K_crash).astype(float) * LR
p_is = is_payoffs.mean()
se_is = is_payoffs.std() / np.sqrt(N_paths)

# Crude MC for same rare event
Z_cr = np.random.standard_normal(N_paths)
S_T_cr = S0_crash * np.exp(mu_orig*T_crash + sigma_crash*np.sqrt(T_crash)*Z_cr)
p_crude_crash = (S_T_cr < K_crash).mean()
se_crude_crash = np.sqrt(max(p_crude_crash*(1-p_crude_crash)/N_paths, 1e-20))
t_is = time.time() - t0

# Closed form for the rare event
d2_crash = (np.log(K_crash/S0_crash) + mu_orig * T_crash) / (sigma_crash * np.sqrt(T_crash))
p_exact_crash = norm.cdf(d2_crash)

vr_av = (se_crude / se_av)**2 if se_av > 0 else float('inf')
vr_strat = (se_crude / se_strat)**2 if se_strat > 0 else float('inf')
vr_is = (se_crude_crash / se_is)**2 if (se_is > 0 and se_crude_crash > 0) else float('inf')

print("Technique Comparison (AAPL > $200 binary contract):")
print(f"")
print(f"{'Technique':<25} {'Estimate':>10} {'Std Error':>12} {'VR Ratio':>10} {'Time(ms)':>10}")
print(f"{'-'*67}")
print(f"{'Crude MC':<25} {p_crude:>10.6f} {se_crude:>12.6f} {'1.0x':>10} {t_crude*1000:>10.1f}")
print(f"{'Antithetic Variates':<25} {p_av:>10.6f} {se_av:>12.6f} {f'{vr_av:.1f}x':>10} {t_av*1000:>10.1f}")
print(f"{'Stratified (J=20)':<25} {p_strat:>10.6f} {se_strat:>12.6f} {f'{vr_strat:.1f}x':>10} {t_strat*1000:>10.1f}")
print(f"{'BS Exact':<25} {p_exact:>10.6f} {'—':>12} {'—':>10} {'<0.1':>10}")
print()
print(f"Rare Event: P(S&P500 drops 20% in 1 week)  [Exact: {p_exact_crash:.2e}]")
print(f"{'Crude MC':<25} {p_crude_crash:>10.6f} {se_crude_crash:>12.6f} {'1.0x':>10}")
print(f"{'Importance Sampling':<25} {p_is:>10.2e} {se_is:>12.2e} {f'{vr_is:.1f}x' if np.isfinite(vr_is) else 'INF':>10} {t_is*1000:>10.1f}")
print()

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MODULE 3: PARTICLE FILTER (Election Night Simulation)             ║
# ╚══════════════════════════════════════════════════════════════════════╝
print(DIVIDER)
print("MODULE 3: PARTICLE FILTER (Election Night Tracker)")
print(DIVIDER)

class PredictionMarketParticleFilter:
    def __init__(self, N_particles=5000, prior_prob=0.5,
                 process_vol=0.05, obs_noise=0.03):
        self.N = N_particles
        self.process_vol = process_vol
        self.obs_noise = obs_noise
        self.logit_particles = logit(prior_prob) + np.random.normal(0, 0.5, N_particles)
        self.weights = np.ones(N_particles) / N_particles
        self.history = []

    def update(self, observed_price):
        # Clamp observation to (0.01, 0.99) for numerical safety
        observed_price = np.clip(observed_price, 0.01, 0.99)
        
        noise = np.random.normal(0, self.process_vol, self.N)
        self.logit_particles += noise
        prob_particles = expit(self.logit_particles)
        log_likelihood = -0.5 * ((observed_price - prob_particles) / self.obs_noise)**2
        log_weights = np.log(self.weights + 1e-300) + log_likelihood
        log_weights -= log_weights.max()
        self.weights = np.exp(log_weights)
        self.weights /= self.weights.sum()
        ess = 1.0 / np.sum(self.weights**2)
        if ess < self.N / 2:
            self._systematic_resample()
        self.history.append(self.estimate())

    def _systematic_resample(self):
        cumsum = np.cumsum(self.weights)
        u = (np.arange(self.N) + np.random.uniform()) / self.N
        indices = np.searchsorted(cumsum, u)
        indices = np.clip(indices, 0, self.N - 1)
        self.logit_particles = self.logit_particles[indices]
        self.weights = np.ones(self.N) / self.N

    def estimate(self):
        probs = expit(self.logit_particles)
        return np.average(probs, weights=self.weights)

    def credible_interval(self, alpha=0.05):
        probs = expit(self.logit_particles)
        sorted_idx = np.argsort(probs)
        sorted_probs = probs[sorted_idx]
        sorted_weights = self.weights[sorted_idx]
        cumw = np.cumsum(sorted_weights)
        lo_idx = min(np.searchsorted(cumw, alpha / 2), self.N - 1)
        hi_idx = min(np.searchsorted(cumw, 1 - alpha / 2), self.N - 1)
        return sorted_probs[lo_idx], sorted_probs[hi_idx]

# Tuning: higher process_vol to track fast-moving market
pf = PredictionMarketParticleFilter(
    prior_prob=0.50, process_vol=0.10, obs_noise=0.02, N_particles=10_000
)

observations = [0.50, 0.52, 0.55, 0.53, 0.58, 0.61, 0.60,
                0.65, 0.68, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95]

print(f"Assumption:    Logit random walk state evolution, Gaussian observation noise")
print(f"Parameters:    N_particles=10,000, σ_process=0.10, σ_obs=0.02")
print(f"Scenario:      Candidate A gradually wins — market prices drift 0.50 → 0.95")
print()
print(f"{'Hour':>6}  {'Market Price':>12}  {'Filtered Est':>12}  {'95% Credible Interval':>24}")
print(f"{'-'*58}")

for t, obs in enumerate(observations):
    pf.update(obs)
    ci = pf.credible_interval()
    print(f"{t:>5}h  {obs:>12.3f}  {pf.estimate():>12.3f}  ({ci[0]:.3f}, {ci[1]:.3f})")

tracking_errors = [abs(obs - est) for obs, est in zip(observations, pf.history)]
print(f"\nMean tracking error:   {np.mean(tracking_errors):.4f}")
print(f"Max tracking error:    {np.max(tracking_errors):.4f}")
print()

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MODULE 4: COPULA MODELING (Swing State Portfolio)                  ║
# ╚══════════════════════════════════════════════════════════════════════╝
print(DIVIDER)
print("MODULE 4: COPULA DEPENDENCY MODELING (Swing State Portfolio)")
print(DIVIDER)

probs_cop = [0.52, 0.53, 0.51, 0.48, 0.50]
state_names = ['PA', 'MI', 'WI', 'GA', 'AZ']
N_cop = 500_000

corr = np.array([
    [1.0, 0.7, 0.7, 0.4, 0.3],
    [0.7, 1.0, 0.8, 0.3, 0.3],
    [0.7, 0.8, 1.0, 0.3, 0.3],
    [0.4, 0.3, 0.3, 1.0, 0.5],
    [0.3, 0.3, 0.3, 0.5, 1.0],
])

# Gaussian copula
rng_g = np.random.default_rng(123)
L = np.linalg.cholesky(corr)
Z_g = rng_g.standard_normal((N_cop, 5))
X_g = Z_g @ L.T
U_g = norm.cdf(X_g)
gauss_out = (U_g < np.array(probs_cop)).astype(int)

# Student-t copula (nu=4)
rng_t = np.random.default_rng(456)
Z_t = rng_t.standard_normal((N_cop, 5))
X_t = Z_t @ L.T
S_chi = rng_t.chisquare(4, N_cop) / 4.0
T_vals = X_t / np.sqrt(S_chi[:, None])
U_t = t_dist.cdf(T_vals, 4)
t_out = (U_t < np.array(probs_cop)).astype(int)

# Clayton copula
rng_c = np.random.default_rng(789)
theta_c = 2.0
V_c = rng_c.gamma(1/theta_c, 1, N_cop)
E_c = rng_c.exponential(1, (N_cop, 5))
U_c = (1 + E_c / V_c[:, None])**(-1/theta_c)
clay_out = (U_c < np.array(probs_cop)).astype(int)

# Joint probabilities
p_sweep_indep = np.prod(probs_cop)
p_sweep_gauss = gauss_out.all(axis=1).mean()
p_sweep_t = t_out.all(axis=1).mean()
p_sweep_clay = clay_out.all(axis=1).mean()

p_lose_indep = np.prod([1-p for p in probs_cop])
p_lose_gauss = (1-gauss_out).all(axis=1).mean()
p_lose_t = (1-t_out).all(axis=1).mean()
p_lose_clay = (1-clay_out).all(axis=1).mean()

wins_gauss = gauss_out.sum(axis=1)
wins_t = t_out.sum(axis=1)
wins_clay = clay_out.sum(axis=1)

print(f"Assumption:    Sklar's theorem — marginals independent of dependency structure")
print(f"States:        {', '.join(state_names)}")
print(f"Marginal P:    {', '.join(f'{p:.2f}' for p in probs_cop)}")
print(f"Correlation:   Rust Belt (PA/MI/WI) ρ≈0.7, Sunbelt (GA/AZ) ρ≈0.5")
print(f"N_simulations: {N_cop:,}")
print()
print("⚠️  WARNING: Gaussian copula has ZERO tail dependence (λ_U = λ_L = 0)")
print("    Student-t copula (ν=4) captures joint extreme co-movement")
print("    Clayton copula captures lower-tail dependence (crash contagion)")
print()

print(f"{'Joint Outcome':<25} {'Independent':>12} {'Gaussian':>12} {'t-copula':>12} {'Clayton':>12}")
print(f"{'-'*73}")
print(f"{'P(sweep all 5)':<25} {p_sweep_indep:>12.4f} {p_sweep_gauss:>12.4f} {p_sweep_t:>12.4f} {p_sweep_clay:>12.4f}")
print(f"{'P(lose all 5)':<25} {p_lose_indep:>12.4f} {p_lose_gauss:>12.4f} {p_lose_t:>12.4f} {p_lose_clay:>12.4f}")
print()

print("Win Count Distribution (how many of 5 states won):")
print(f"{'# Wins':<10} {'Independent':>12} {'Gaussian':>12} {'t-copula':>12} {'Clayton':>12}")
print(f"{'-'*58}")
for w in range(6):
    pi = 0  # compute independent distribution
    from itertools import combinations
    # brute force P(exactly w wins) for independent case
    total = 0
    for combo in combinations(range(5), w):
        prob = 1.0
        for i in range(5):
            if i in combo:
                prob *= probs_cop[i]
            else:
                prob *= (1 - probs_cop[i])
        total += prob
    pi = total
    pg = (wins_gauss == w).mean()
    pt = (wins_t == w).mean()
    pc = (wins_clay == w).mean()
    print(f"{w:<10} {pi:>12.4f} {pg:>12.4f} {pt:>12.4f} {pc:>12.4f}")

# Correlation amplification
print(f"\n🔑 Key Insight:")
print(f"   Independent P(sweep):  {p_sweep_indep:.4f}")
print(f"   Gaussian P(sweep):     {p_sweep_gauss:.4f}  ({p_sweep_gauss/p_sweep_indep:.1f}x amplification)")
print(f"   t-copula P(sweep):     {p_sweep_t:.4f}  ({p_sweep_t/p_sweep_indep:.1f}x amplification)")
print(f"   Clayton P(sweep):      {p_sweep_clay:.4f}  ({p_sweep_clay/p_sweep_indep:.1f}x amplification)")
print()

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MODULE 5: AGENT-BASED SIMULATION (Market Microstructure)          ║
# ╚══════════════════════════════════════════════════════════════════════╝
print(DIVIDER)
print("MODULE 5: AGENT-BASED MARKET SIMULATION")
print(DIVIDER)

class PredictionMarketABM:
    def __init__(self, true_prob, n_informed=10, n_noise=50, n_mm=5):
        self.true_prob = true_prob
        self.price = 0.50
        self.price_history = [self.price]
        self.best_bid = 0.49
        self.best_ask = 0.51
        self.n_informed = n_informed
        self.n_noise = n_noise
        self.n_mm = n_mm
        self.volume = 0
        self.informed_pnl = 0
        self.noise_pnl = 0

    def step(self):
        total = self.n_informed + self.n_noise + self.n_mm
        r = np.random.random()
        if r < self.n_informed / total:
            self._informed_trade()
        elif r < (self.n_informed + self.n_noise) / total:
            self._noise_trade()
        else:
            self._mm_update()
        self.price_history.append(self.price)

    def _informed_trade(self):
        signal = self.true_prob + np.random.normal(0, 0.02)
        if signal > self.best_ask + 0.01:
            size = min(0.1, abs(signal - self.price) * 2)
            self.price += size * self._kyle_lambda()
            self.volume += size
            self.informed_pnl += (self.true_prob - self.best_ask) * size
        elif signal < self.best_bid - 0.01:
            size = min(0.1, abs(self.price - signal) * 2)
            self.price -= size * self._kyle_lambda()
            self.volume += size
            self.informed_pnl += (self.best_bid - self.true_prob) * size
        self.price = np.clip(self.price, 0.01, 0.99)
        self._update_book()

    def _noise_trade(self):
        direction = np.random.choice([-1, 1])
        size = np.random.exponential(0.02)
        self.price += direction * size * self._kyle_lambda()
        self.price = np.clip(self.price, 0.01, 0.99)
        self.volume += size
        self.noise_pnl -= abs(self.price - self.true_prob) * size * 0.5
        self._update_book()

    def _mm_update(self):
        spread = max(0.02, 0.05 * (1 - self.volume / 100))
        self.best_bid = self.price - spread / 2
        self.best_ask = self.price + spread / 2

    def _kyle_lambda(self):
        sigma_v = abs(self.true_prob - self.price) + 0.05
        sigma_u = 0.1 * np.sqrt(self.n_noise)
        return sigma_v / (2 * sigma_u)

    def _update_book(self):
        spread = self.best_ask - self.best_bid
        self.best_bid = self.price - spread / 2
        self.best_ask = self.price + spread / 2

    def run(self, n_steps=1000):
        for _ in range(n_steps):
            self.step()
        return np.array(self.price_history)

scenarios = [
    {"true_prob": 0.65, "n_informed": 10, "n_noise": 50, "n_mm": 5, "label": "Baseline (10:50 informed:noise)"},
    {"true_prob": 0.65, "n_informed": 30, "n_noise": 30, "n_mm": 5, "label": "High info (30:30 informed:noise)"},
    {"true_prob": 0.65, "n_informed": 5,  "n_noise": 80, "n_mm": 5, "label": "Noisy mkt  (5:80 informed:noise)"},
]

print(f"Assumption:    Kyle (1985) microstructure, heterogeneous agents")
print(f"True prob:     0.65 | Starting price: 0.50 | 2,000 time steps")
print(f"Agent types:   Informed (signal ± 0.02), Noise (random), Market Maker")
print()

print(f"{'Scenario':<35} {'Final Price':>12} {'Error':>8} {'Inf P&L':>10} {'Noise P&L':>10} {'Volume':>10}")
print(f"{'-'*87}")

for sc in scenarios:
    sim = PredictionMarketABM(
        true_prob=sc["true_prob"],
        n_informed=sc["n_informed"],
        n_noise=sc["n_noise"],
        n_mm=sc["n_mm"]
    )
    prices = sim.run(n_steps=2000)
    err = abs(prices[-1] - sc["true_prob"])
    print(f"{sc['label']:<35} {prices[-1]:>12.4f} {err:>8.4f} {sim.informed_pnl:>10.2f} {sim.noise_pnl:>10.2f} {sim.volume:>10.1f}")

# Price convergence for baseline
np.random.seed(99)
sim_baseline = PredictionMarketABM(true_prob=0.65, n_informed=10, n_noise=50, n_mm=5)
prices_bl = sim_baseline.run(n_steps=2000)

milestones = [0, 100, 250, 500, 1000, 1500, 2000]
print(f"\nPrice Convergence (Baseline scenario):")
print(f"{'Step':>8} {'Price':>10} {'|Error|':>10}")
print(f"{'-'*30}")
for m in milestones:
    print(f"{m:>8} {prices_bl[m]:>10.4f} {abs(prices_bl[m] - 0.65):>10.4f}")

print()

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SUMMARY DASHBOARD                                                  ║
# ╚══════════════════════════════════════════════════════════════════════╝
print(DIVIDER)
print("FINAL SUMMARY — QUANT-SIM v1.0.0 TEST RUN")
print(DIVIDER)
print()

# Verdicts
mc_pass = abs(p_crude - p_exact) < 2 * se_crude
av_pass = vr_av > 1.5
strat_pass = vr_strat > 1.0
is_works = p_is > 0 and se_is < p_is
pf_pass = np.mean(tracking_errors) < 0.05
cop_pass = p_sweep_gauss > p_sweep_indep * 1.5
abm_pass = abs(prices_bl[-1] - 0.65) < 0.10

results = [
    ("1. Crude Monte Carlo",
     f"P(AAPL>$200) = {p_crude:.4f} ± {se_crude:.4f}  [exact: {p_exact:.4f}]",
     mc_pass),
    ("2a. Antithetic Variates",
     f"{vr_av:.1f}x variance reduction vs crude MC",
     av_pass),
    ("2b. Stratified Sampling",
     f"{vr_strat:.1f}x variance reduction (J=20 strata)",
     strat_pass),
    ("2c. Importance Sampling",
     f"P(20% crash) = {p_is:.2e} ± {se_is:.2e}  [exact: {p_exact_crash:.2e}]",
     is_works),
    ("3. Particle Filter",
     f"Mean tracking error = {np.mean(tracking_errors):.4f}, final = {pf.history[-1]:.3f}",
     pf_pass),
    ("4. Copula Modeling",
     f"Correlation amplifies sweep prob {p_sweep_gauss/p_sweep_indep:.1f}x (Gaussian) to {p_sweep_clay/p_sweep_indep:.1f}x (Clayton)",
     cop_pass),
    ("5. Agent-Based Sim",
     f"Price converged to {prices_bl[-1]:.4f} (true: 0.65, error: {abs(prices_bl[-1]-0.65):.4f})",
     abm_pass),
]

all_pass = True
for name, detail, passed in results:
    icon = "✅" if passed else "❌"
    all_pass = all_pass and passed
    print(f"  {icon} {name}")
    print(f"     {detail}")
    print()

print(DIVIDER)
if all_pass:
    print("🎯 ALL MODULES PASSED — Engine is operational.")
else:
    failed = [r[0] for r in results if not r[2]]
    print(f"⚠️  {len(failed)} module(s) need attention: {', '.join(failed)}")
print(DIVIDER)
print()
print("Disclaimer: Models are tools for thinking, not oracles. Not financial advice.")
