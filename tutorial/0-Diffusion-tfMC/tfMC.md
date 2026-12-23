Here is the historical evolution of the **Uniform-Acceptance Force-Bias Monte Carlo (UFMC / tfMC)** method, highlighting the core differences in their mathematical formulations.

---

### 1. Historical Evolution Timeline

* **1978–1979 | Classical Force-Bias Monte Carlo (fbMC)**
  * **Key Works:** Pangali et al. (*Chem. Phys. Lett.*, 1978) & Rao et al. (*J. Chem. Phys.*, 1979).
  * **Milestone:** Introduced deterministic atomic forces into trial displacement probabilities to bias atoms toward lower-energy configurations. However, it still relied on a Metropolis **accept/reject step**, limiting parallelization and efficiency in dense systems.

* **1991–1992 | Birth of the Uniform-Acceptance Algorithm**
  * **Key Work:** G. Dereli (*Mol. Simul.* 8, 351, 1992).
  * **Milestone:** Demonstrated that if the maximum displacement $\Delta_{\max}$ is sufficiently small and the force-bias parameter is properly chosen, the acceptance probability approaches **100% (uniform acceptance)**, allowing all atoms to move simultaneously without rejection. Dereli termed it "Dynamic Monte Carlo" and tested it only on small hydrated ion clusters.

* **2010 | Revival & Formal Naming as UFMC**
  * **Key Work:** M. Timonova, J. Groenewegen, and B. J. Thijsse (*Phys. Rev. B* 81, 144107, 2010).
  * **Milestone:** Rediscovered Dereli's algorithm, officially coined the name **Uniform-Acceptance Force-Bias Monte Carlo (UFMC)**, and applied it to complex solid-state materials (e.g., silicon surface diffusion, melting, and crystallization). They established practical upper bounds for $\Delta_{\max}$ to preserve detailed balance.

* **2012 | First-Principles Derivation & Time-Stamping (tfMC)**
  * **Key Work:** M. J. Mees, G. Pourtois, E. C. Neyts, B. J. Thijsse, and A. Stesmans (*Phys. Rev. B* 85, 134301, 2012).
  * **Milestone:** Re-derived the transition probability distribution rigorously from canonical ensemble statistical mechanics, resolving mathematical ambiguities in Dereli's heuristic formulation. Crucially, they introduced a statistically meaningful physical timestep ($\langle\Delta t\rangle$) per MC step, renaming the framework **Time-Stamped Force-Bias Monte Carlo (tfMC)**.

* **2014–Present | Curvature-Corrected Timescales & Broad Adoption**
  * **Key Work:** K. M. Bal and E. C. Neyts (*J. Chem. Phys.* 141, 204104, 2014).
  * **Milestone:** Refined the physical interpretation of the tfMC timescale by showing that effective acceleration depends on the local curvature (vibrational frequency) of the potential energy surface (PES). The algorithm was subsequently integrated into major codes like **LAMMPS** (`fix tfmc`), **QuantumATK**, and **ADF ReaxFF**.

---

### 2. Core Mathematical Differences Across Formulations

The fundamental mathematical shift lies in **how the trial displacement probability density $P(\Delta \mathbf{r})$ is normalized**, **how the force-bias factor is parameterized**, and **how physical time $\langle\Delta t\rangle$ is mapped**.

#### A. Classical fbMC ([Pangali / Rao, 1978](https://doi.org/10.1016/0009-2614(78)84003-2))
In traditional fbMC, a trial displacement $\Delta \mathbf{r}_i$ for atom $i$ within a cubic box $[-\Delta_{\max}, \Delta_{\max}]^3$ is drawn from:
$$T(\mathbf{r}_i \to \mathbf{r}_i + \Delta \mathbf{r}_i) = \frac{\exp(\lambda \beta \mathbf{F}_i^{\text{old}} \cdot \Delta \mathbf{r}_i)}{Z(\mathbf{F}_i^{\text{old}})}, \qquad Z(\mathbf{F}) = \int_{[-\Delta_{\max}, \Delta_{\max}]^3} \exp(\lambda \beta \mathbf{F} \cdot \Delta \mathbf{r}) \, d(\Delta \mathbf{r})$$
* **Key Feature:** $\lambda$ is a tunable parameter (typically $0 \le \lambda \le 1$). Because the reverse move has displacement $-\Delta \mathbf{r}_i$ under force $\mathbf{F}_i^{\text{new}}$, the proposal ratio is $\frac{T(\text{new} \to \text{old})}{T(\text{old} \to \text{new})} = \frac{Z(\mathbf{F}_i^{\text{old}})}{Z(\mathbf{F}_i^{\text{new}})} \exp\!\left[-\lambda \beta (\mathbf{F}_i^{\text{old}} + \mathbf{F}_i^{\text{new}}) \cdot \Delta \mathbf{r}_i\right]$. Detailed balance is enforced by the Metropolis acceptance criterion:
  $$A_{\text{acc}} = \min \left( 1, \, \frac{Z(\mathbf{F}_i^{\text{old}})}{Z(\mathbf{F}_i^{\text{new}})} \exp\!\left[-\beta \Delta U - \lambda \beta (\mathbf{F}_i^{\text{old}} + \mathbf{F}_i^{\text{new}}) \cdot \Delta \mathbf{r}_i \right] \right)$$

---

#### B. [Dereli (1992)](https://doi.org/10.1080/08927029208022490) & [Timonova et al. UFMC (2010)](https://doi.org/10.1103/PhysRevB.81.144107)
Dereli fixed the bias parameter to **$\lambda = \frac{1}{2}$** and required $\Delta_{\max} \to 0$ (small enough that forces vary linearly over the step: $\Delta U \approx -\frac{1}{2}(\mathbf{F}_i^{\text{old}} + \mathbf{F}_i^{\text{new}}) \cdot \Delta \mathbf{r}_i$ and $Z(\mathbf{F}_i^{\text{old}})/Z(\mathbf{F}_i^{\text{new}}) \to 1$). Substituting this trapezoidal expansion into the Metropolis exponent cancels it to leading order:
$$-\beta \Delta U - \frac{1}{2}\beta (\mathbf{F}_i^{\text{old}} + \mathbf{F}_i^{\text{new}}) \cdot \Delta \mathbf{r}_i \approx 0 \implies A_{\text{acc}} \to 1$$

For a Cartesian component $\alpha \in \{x, y, z\}$ of atom $i$, defining the dimensionless bias parameter $\gamma_{i,\alpha} = \frac{\beta F_{i,\alpha} \Delta_{\max}}{2} = \frac{F_{i,\alpha} \Delta_{\max}}{2 k_B T}$, the normalized 1D probability density in **UFMC** is:
$$P_{\text{UFMC}}(\Delta r_{i,\alpha}) = \frac{\gamma_{i,\alpha}}{2 \Delta_{\max} \sinh(\gamma_{i,\alpha})} \exp\!\left( \frac{\gamma_{i,\alpha} \Delta r_{i,\alpha}}{\Delta_{\max}} \right), \quad \Delta r_{i,\alpha} \in [-\Delta_{\max}, \Delta_{\max}]$$
*(Note the factor of $2$ in the denominator, ensuring $\int_{-\Delta_{\max}}^{\Delta_{\max}} P_{\text{UFMC}}(\Delta r)\,d(\Delta r) = 1$; in ArrayFF this proposal is implemented in `ForceBiasMove`.)*
* **Limitations of UFMC Math:**
  1. **No Mass Scaling:** All atoms share the exact same $\Delta_{\max}$, regardless of atomic mass ($m_i$), leading to unphysical relative dynamics in multi-element systems.
  2. **No Time Mapping:** Iterations are purely dimensionless MC steps ($N_{\text{MC}}$).

---

#### C. [Mees et al. tfMC (2012)](https://doi.org/10.1103/PhysRevB.85.134301)
Mees et al. re-derived the conditional transition probability directly from the canonical Boltzmann factor integrated over the displacement window, and introduced **atomic mass scaling** so that lighter atoms move faster than heavier atoms, matching Newtonian thermal velocity distributions ($v_i \propto m_i^{-1/2}$).

1. **Mass-Scaled Maximum Displacement ($\Delta_i$, Eq. 23):**
   Instead of a global $\Delta_{\max}$, each species $i$ receives a mass-adjusted maximum displacement relative to the lightest mobile atom ($m_{\min}$) in the system:
   $$\Delta_i = \Delta_{\max} \left( \frac{m_{\min}}{m_i} \right)^{1/2}$$
   *(Note: In ArrayFF `TimeStampedMove`, the default `mass_exponent=0.5` follows Mees et al. Eq. 23; setting `mass_exponent=0.25` switches to the harmonic-curvature scaling discussed by Bal & Neyts.)*

2. **Exact Conditional Probability Density (Eq. 11):**
   Defining $\xi = \Delta r_{i,\alpha} / \Delta_i \in [-1, 1]$ and $\gamma_{i,\alpha} = \frac{F_{i,\alpha} \Delta_i}{2 k_B T}$, the normalized dimensionless density in Mees et al. Eq. (11) (implemented in ArrayFF's `TimeStampedMove` / `sample_mees_xi`) is:
   $$P_{\text{tfMC}}(\xi; \gamma) = \exp\!\big(2 \min(\gamma \xi, 0)\big) \, \frac{1 - \exp\!\big(-2 |\gamma| (1 - |\xi|)\big)}{1 - \exp(-2 |\gamma|)}, \quad \xi \in [-1, 1]$$
   Unlike the uniform-limit exponential UFMC density, $P_{\text{tfMC}}(\xi; \gamma)$ smoothly approaches the **triangular density** $P(\xi; 0) = 1 - |\xi|$ (with $\langle|\xi|\rangle = 1/3$) as $\gamma \to 0$, and is sampled exactly (e.g., via rejection sampling as in LAMMPS `fix tfmc` and `arrayff.mc.force_bias.sample_mees_xi`).

3. **Physical Time-Stamp Equation ($\langle\Delta t\rangle$, Eq. 26):**
   Equating the mean absolute displacement in the free-particle ($\gamma \to 0$) limit, $\langle|\Delta r|\rangle = \Delta_i / 3$, to the Maxwell–Boltzmann thermal speed $\langle|v|\rangle = \sqrt{2 k_B T / (\pi m_i)}$ yields the average physical time elapsed per tfMC step:
   $$\langle\Delta t\rangle = \frac{\Delta_{\max}}{3} \sqrt{\frac{\pi m_{\min}}{2 k_B T}}$$
   Notice that $\langle\Delta t\rangle$ is linear in $\Delta_{\max}$ and has dimensions of **time** ($\text{L} \cdot \sqrt{\text{M} / (\text{M L}^2 \text{T}^{-2})} = \text{T}$). In ArrayFF, `MCRunResult.time` accumulates $\langle\Delta t\rangle$ in **ASE internal time units** ($\text{\AA}\sqrt{\text{u}/\text{eV}} \approx 10.1805\,\text{fs}$); divide by `1000.0 * ase.units.fs` to convert to picoseconds.

---

#### D. [Bal & Neyts Curvature Correction (2014)](https://doi.org/10.1063/1.4902136)
Bal and Neyts demonstrated that the free-particle Mees formula underestimates the true physical time elapsed during activated barrier-crossing events. For an atom vibrating in a local harmonic well of angular frequency $\omega$, equating the harmonic-well displacement distribution to the tfMC step yields an effective timestep that scales quadratically with $\Delta_{\max}$ and linearly with $\omega$:
$$\Delta t_{\text{eff}} \propto \frac{m_{\min} \omega \Delta_{\max}^2}{k_B T}$$
which has dimensions of **time** ($\text{M} \cdot \text{T}^{-1} \cdot \text{L}^2 / (\text{M L}^2 \text{T}^{-2}) = \text{T}$). This explains why tfMC achieves orders-of-magnitude acceleration over Molecular Dynamics: high-frequency vibrations are averaged out, while low-frequency (soft) modes along reaction coordinates are sampled much faster per unit of computational effort.

---

### Summary Comparison Table

| Feature | Classical fbMC (1978) | Dereli / UFMC (1992 / 2010) | tfMC (Mees et al., 2012) |
| :--- | :--- | :--- | :--- |
| **Acceptance Rate** | $< 100\%$ (Metropolis test required) | **$100\%$** (Uniform acceptance) | **$100\%$** (Uniform acceptance; optional `"metropolis"`) |
| **Bias Parameter ($\lambda$)** | Tunable ($0 \le \lambda \le 1$) | Fixed at **$\lambda = 1/2$** | Fixed at **$\lambda = 1/2$** |
| **Zero-Force Limit ($\gamma \to 0$)** | Uniform on $[-\Delta_{\max}, \Delta_{\max}]$ | Uniform on $[-\Delta_{\max}, \Delta_{\max}]$ | **Triangular** $1 - |\xi|$ on $[-\Delta_i, \Delta_i]$ |
| **Atomic Displacement Bound** | Single global $\Delta_{\max}$ | Single global $\Delta_{\max}$ | **Mass-scaled:** $\Delta_i = \Delta_{\max}(m_{\min}/m_i)^{1/2}$ |
| **Update Scheme** | Sequential (1 atom per step) | Simultaneous (all atoms) | Simultaneous (all atoms) |
| **Physical Time ($\langle\Delta t\rangle$)** | None | None | **Explicitly defined:** $\frac{\Delta_{\max}}{3}\sqrt{\frac{\pi m_{\min}}{2 k_B T}}$ |
