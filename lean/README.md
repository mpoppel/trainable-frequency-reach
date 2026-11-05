# Lean 4 formalisation (Appendix A)

One file, `ResolutionTheory.lean`, in parts (`section`s) that follow the paper; the table at the top of the file maps
each paper result to its theorems. `Axioms.lean` prints the axioms of the 122 main theorems; `#print axioms` covers everything a theorem uses, so this also
checks the 49 auxiliary lemmas.

## Build

```
lake update
lake exe cache get          # Mathlib build cache (first time only)
lake build
lake env lean Axioms.lean   # every line must list only propext, Classical.choice, Quot.sound
```

Lean and Mathlib `v4.28.0` (`lean-toolchain`, `lakefile.toml`).

## Computer-assisted step

`real_br_reach` and `real_br_reach_const` take sign conditions on the best-response field as hypotheses
(`SignCond Ω`, `SignCondEven Ω`). They are proved analytically for `Ω ≥ 6π` (`signCond_of_ge`) and `Ω ≥ 8π`
(`signCondEven_of_ge`); below, they are verified by rigorous interval arithmetic (Arb, via `python-flint`):

```
pip install python-flint
python certify_signcond_odd.py    # odd part N_-, pi <= Omega <= 6 pi
python certify_signcond_even.py   # even part N_0 (constant included), pi <= Omega <= 8 pi
```

Statements written by the authors; proofs produced with AI assistance (Aristotle, Harmonic, for the parts `Sinc` to
`LineGradient`; Claude, Anthropic, for `RealLine` and `RealLineConst`) and checked by Lean.
