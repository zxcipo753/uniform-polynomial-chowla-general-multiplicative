# Uniform Polynomial Twists of Two-Point Multiplicative Correlations, Quantitative Affine-Form Decay, and Disjointness for Continuous Skew Products

**Peiwei Wu** and **Qian Peng** (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au))

Preprint 1.0.0 · December 12, 2026 · [Repository](https://github.com/zxcipo753/uniform-polynomial-chowla-general-multiplicative)

## Results

All averages are ordinary averages. The degree bound is fixed, and the real polynomial coefficients may change with the averaging length.

1. **Finite-scale cancellation.** For any two 1-bounded multiplicative functions and fixed positive shift, a large correlation forces simultaneous rational approximation of all nonconstant coefficients. A bound in terms of truncated pretentious distance gives uniform cancellation for a fixed strongly aperiodic factor, even when the other factor varies with the scale.
2. **Affine forms.** For two fixed nonproportional integer affine forms with positive slopes, a Möbius or Liouville factor gives a bound of $O(X(\log X)^{-c_k})$ uniformly in the multiplicative partner and the polynomial of degree at most $k$. The rational exponent $c_k>0$ is explicit in (1). A fixed strongly aperiodic factor gives $o(X)$.
3. **Disjointness.** Continuous extensions of unipotent affine maps on compact metrizable abelian groups have zero topological entropy and uniform disjointness from every fixed strongly aperiodic multiplicative function when each fiber needs $o(H)$ orbit balls of length $H$, uniformly at each fixed resolution. For a fixed continuous torus translation cocycle, the estimate is simultaneous in the rotation vector and the initial point.

The proof uses a long trace with separately centered prime bands, a fourth moment over additive rectangles, and the [short exponential sum theorem of Matomäki, Radziwiłł and Tao](https://arxiv.org/pdf/1503.05121v3#page=6). The [earlier paper by Wu and Peng](https://doi.org/10.5281/zenodo.25114875) treats the two-point Chowla and skew product cases for Möbius and Liouville.

## Manuscript and finite checks

Build the self-contained LaTeX source with Tectonic.

```sh
tectonic main.tex
```

The companion uses only the Python standard library. Run either mode from the repository root.

```sh
python3 verify_general_mult_poly_chowla.py --mode quick
python3 verify_general_mult_poly_chowla.py --mode full
```

The full mode checks rational exponent budgets through degree 48, formal phase identities, matrix traces, 7,803 closed walks, 13,530 reciprocal rectangle cases and 70 negative controls. It also tests the affine change of variables, the unipotent orbit formula and the fiber second moment. Numerical examples extend to $X=100{,}000$. The asymptotic estimates and limiting arguments are proved in the manuscript.

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
