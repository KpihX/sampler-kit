# Random-Variable Sampling, from Theory to Code — A Jupyter Toolkit for Common Distributions with Proofs and Practical Implementations

> A compact, rigorous set of Jupyter notebooks that shows how to build random number generators and samplers, following common known distributions (uniform, normal, ...) from first principles — with math you can trust and code you can reuse.

## 📦 What’s inside

- **Linear Congruential Generator (LCG)** — a lightweight, pluggable source of $U(0,1)$ uniforms.Notebook: [Linear_Congruential_Generator.ipynb](sandbox:/mnt/data/Linear_Congruential_Generator.ipynb)
- **Inverse Transform Simulation** — generate samples via the quantile $F^{-1}$ or the generalized inverse $G$ for discrete laws.Notebook: [Inverse_Transform_Simulation.ipynb](sandbox:/mnt/data/Inverse_Transform_Simulation.ipynb)
- **Rejection Sampling (Accept–Reject)** — sample from densities without a closed-form quantile by enveloping with $M g$.Notebook: [Rejection_Sampling_Simulation.ipynb](sandbox:/mnt/data/Rejection_Sampling_Simulation.ipynb)
- **2D Gaussian via Box–Muller (Polar form)** — transform two uniforms into a bivariate normal and then to any $\mathcal{N}(\mu,\Sigma)$ via Cholesky.
  Notebook: [Box_Muller_2D_Gaussian.ipynb](sandbox:/mnt/data/Box_Muller_2D_Gaussian.ipynb)

Each notebook shares a common style: **theory first**, then **well-commented functions**, then **worked examples** with visual checks.

---

## 🚀 Quick start

1. Open any notebook in **Jupyter**, **JupyterLab**, or **VS Code**.
2. Run the first cells to import utilities; then execute the example blocks.
3. To switch uniform sources, pass your generator (e.g., `uniform01_lcg`) to functions that accept a `uniform01` argument.

> **Note on interactive 3D in the LCG notebook**: to enable dynamic 3D plots in a pure Jupyter environment, **uncomment** the line `# %matplotlib widget`. It is commented by default because VS Code does not recognize this magic reliably.

---

## 🔢 Linear Congruential Generator (LCG)

**Model.** $X_{n+1} = (a X_n + c) \bmod m$, and $U_n = X_n / m$.
**Goal.** Provide a simple, transparent $U(0,1)$ source to feed the samplers.

**Math (period).** The Hull–Dobell criteria ensure full period $m$ when $c \ne 0$:

1) $c$ is relatively prime to $m$;
2) $a-1$ is divisible by all prime factors of $m$;
3) if $m$ is a multiple of $4$, then $a-1$ is a multiple of $4$.

**Why it matters.** Many methods in this project accept a `uniform01` function. That decouples the **randomness source** from the **transform**. You can plug the LCG to study quality and performance or swap in NumPy’s `Generator` for production.

**Pitfalls and notes.**

- **Serial correlation** and **spectral defects** exist for poor parameters or high dimensions.
- Prefer 32 or 64-bit moduli and vetted parameters; use LCG primarily for teaching, testing, or when reproducibility and simplicity are key.

---

## 📈 Inverse Transform Simulation

**Core theorem (quantile transform).** If $U \sim \mathcal{U}(0,1)$ and $F$ is a CDF with inverse $F^{-1}$ on strictly increasing parts, then $X = F^{-1}(U)$ has CDF $F$. For **general** CDFs (with flats or jumps), use the **generalized inverse** $G(u) = \inf\{x: F(x) \ge u\}$; then $G(U)$ has CDF $F$.

**Continuous laws with closed-form quantiles.** The notebook implements and plots many families, e.g.: Uniform, Exponential, Cauchy, Logistic, Laplace, Weibull and Rayleigh, Pareto, Power on $[0,1]$ and Beta special cases.
For each: define `quantile(u, ...)`, optional `pdf(x, ...)`, then

```python
samples = inverse_transform(quantile, n=60000, uniform01=uniform01_numpy, seed=123, **params)
plot_continuous(samples, pdf=lambda x: f(x, **params), support=(a, b))
```

**Discrete laws via a staircase CDF.** For a finite (or truncated) support $x_0 < \dots < x_{m-1}$ with PMF $p(x_j)$, build the right-continuous CDF `cdf = np.cumsum(pmf_vals)` and apply the **generalized inverse**
$G(u) = \min\{x_j : F(x_j) \ge u\}$ using `np.searchsorted`. Implemented examples: Bernoulli, Discrete Uniform, Geometric (truncated), Poisson (finite envelope via recurrence), Binomial, Categorical.

**Numerical hygiene.** Always clip uniforms to the open interval using `np.finfo(float).eps`:

```python
U = np.clip(U, np.finfo(float).eps, 1 - np.finfo(float).eps)
```

This avoids evaluating quantiles at singular endpoints.

**When to use inverse transform.**

- ✅ $F^{-1}$ is **explicit**, **cheap**, and **well-behaved**.
- ✅ You need exactness and tight control over tails.
- 🔄 If $F^{-1}$ requires numerical solving or is unstable near $0$ or $1$, consider **Rejection Sampling** or a specialized sampler.

---

## 🚦 Rejection Sampling (Accept–Reject)

**Geometric intuition.** Draw uniform points below the envelope $y = M g(x)$: sample $x \sim g$, $u \sim \mathcal{U}(0,1)$, and set $y = u M g(x)$. Points under $f$ satisfy $y \le f(x)$, i.e.
$u \le \frac{f(x)}{M g(x)}$. The accepted abscissae have density $f$.

**Algorithm.**

1) Sample $X \sim g$, $U \sim \mathcal{U}(0,1)$.
2) Accept if $U \le \frac{f(X)}{M g(X)}$; else reject and repeat.

**Correctness and efficiency.** The accepted law is $f$; the average acceptance rate equals $1/M$. Good design picks a proposal $g$ and a tight $M \ge \sup_x f(x)/g(x)$ so that $f/(M g)$ is close to $1$. The method works with **unnormalized** targets $\tilde{f}$ since the normalizing constant cancels in the ratio.

**In the notebook.**

- General engine `accept_reject(pdf_tilde, pdf_prop, sampler_prop, M, n, seed)` with diagnostics.
- Examples:
  - **Normal** via a **Laplace** envelope (analytic $M$ near optimal).
  - **Gamma** with the **Marsaglia–Tsang** accept–reject algorithm ($k>1$) and the standard reduction for $k \le 1$.
  - **Truncated Normal** via base-normal rejection.

**When to use rejection.**

- ✅ No simple $F^{-1}$; you can design a good envelope $M g$.
- ✅ You have an **unnormalized** target.
- ⚠️ Inefficient if $M$ is large or $g$ poorly matches $f$.
- 💡 Prefer specialized variants when available (e.g., Marsaglia–Tsang for Gamma, Ziggurat/Polar for Normal).

---

## 🌀 2D Gaussian via Box–Muller (Polar)

**Transform.** Given $U_1, U_2 \sim \mathcal{U}(0,1)$ independent:
$R = \sqrt{-2 \ln U_1}$, $\Theta = 2 \pi U_2$, and
$Z_1 = R \cos \Theta$, $Z_2 = R \sin \Theta$. Then $(Z_1, Z_2)$ are i.i.d. $\mathcal{N}(0,1)$.
To generate any $\mathcal{N}(\mu,\Sigma)$, compute a Cholesky factor $L$ of $\Sigma$ and set $X = \mu + L Z$.

**In the notebook.** Reusable functions `box_muller(n)`, `gaussian_2d_from_box_muller(n, mu, Sigma)`, plus diagnostics: marginals vs. theoretical PDFs, scatter with $1\sigma$ ellipse.

**When to use.**

- ✅ Exact, simple, two normals per pair of uniforms.
- 🔄 If you want to avoid trigonometry, use **Marsaglia’s polar** method (implemented in the rejection notebook).

---

## 🧭 Choosing the right method (cheat sheet)

| Goal / Situation                               | Use this                                                             | Why                                                 |
| ---------------------------------------------- | -------------------------------------------------------------------- | --------------------------------------------------- |
| Need a simple, transparent uniform source      | **LCG**                                                        | Minimal dependencies; easy to plug and study        |
| Closed-form$F^{-1}$ exists and is stable     | **Inverse Transform**                                          | Exact, fast, no tuning                              |
| Discrete law on finite (or truncated) support  | **Inverse Transform (discrete)**                               | Generalized inverse on staircase CDF                |
| No$F^{-1}$, but a good envelope is available | **Rejection Sampling**                                         | Works with unnormalized targets; acceptance$1/M$  |
| Normal, Gamma, classic families                | **Specialized accept–reject** (e.g., Marsaglia–Tsang, Polar) | State-of-the-art performance and stability          |
| 2D Gaussian (or multivariate via Cholesky)     | **Box–Muller + Cholesky**                                     | Exact, simple mapping to$\mathcal{N}(\mu,\Sigma)$ |

**Decision flow.**

1) Can you write $F^{-1}$ cheaply and robustly? Use **Inverse Transform**.
2) If not, can you design $g$ and a tight $M$? Use **Rejection**.
3) For well-studied families, prefer **specialized algorithms** (often accept–reject under the hood).
4) Always keep the **uniform source** decoupled and tested.

---

## 🛠️ Reuse the code

- **Plug your uniform source**: any function `uniform01(n, seed) -> array in [0,1)` can be passed to the samplers.
- **Add a new continuous distribution** with inverse: implement `quantile(u, **params)` and `pdf(x, **params)`, then call `inverse_transform`.
- **Add a new discrete law**: provide `support` and a `pmf(k)`; call `inverse_transform_discrete`.
- **Add a new rejection sampler**: define `pdf_tilde`, `pdf_prop`, a `sampler_prop`, and a bound `M`; call `accept_reject`.

---

## 🧪 Numerical sanity and stability

- **Clipping**: keep uniforms inside $(\varepsilon,1-\varepsilon)$ with $\varepsilon = \text{np.finfo(float).eps}$ to avoid singular endpoints.
- **Truncation** (discrete infinite supports): grow support until the remaining tail mass is below a tolerance (document it).
- **Moments and plots**: compare empirical mean/variance to theory and overlay histograms with PDFs or PMFs.
- **Reproducibility**: use explicit seeds; keep parameters in the code cells.

---

## 🐍 Python tooling and ecosystem

- **NumPy `Generator`** is used as the default high-quality uniform source; the LCG is included for transparency and experimentation.
- Many standard distributions in practice are provided by libraries through highly tuned algorithms (e.g., normal, gamma). The notebooks here show how to **rebuild** the essentials and understand what the libraries are doing.

---

## 📚 References and classic sources

- L. Devroye, *Non-Uniform Random Variate Generation*.
- G. S. Fishman, *Monte Carlo: Concepts, Algorithms, and Applications*.
- G. Marsaglia and W. W. Tsang, “A Simple Method for Generating Gamma Variables,” 2000.
- G. E. P. Box and M. E. Muller, “A Note on the Generation of Random Normal Deviates,” 1958.
- S. Ross, *Simulation*.
- J. Gentle, *Random Number Generation and Monte Carlo Methods*.

---

## 🧩 Files

- [Linear_Congruential_Generator.ipynb](sandbox:/mnt/data/Linear_Congruential_Generator.ipynb)
- [Inverse_Transform_Simulation.ipynb](sandbox:/mnt/data/Inverse_Transform_Simulation.ipynb)
- [Rejection_Sampling_Simulation.ipynb](sandbox:/mnt/data/Rejection_Sampling_Simulation.ipynb)
- [Box_Muller_2D_Gaussian.ipynb](sandbox:/mnt/data/Box_Muller_2D_Gaussian.ipynb)
