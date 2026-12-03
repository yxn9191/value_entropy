# Candidate budget semantics

The source comment calls M orders and N providers. Its current k increments for every eligible provider-order pair before adding the order to setT. In the minimal fixture,12 orders and10 providers are available; M20 and N10 remain fixed. Increasing eligibility from3 to10 providers per order reduces candidate orders from7 to2, without removing any feasible relation.

The reviewable minimal reference changes only k and its bound to count an order once. It returns12 candidate orders for both fixtures. Worker-cap behavior and the rest of the algorithm remain unchanged. This is not proof that the original author intended an order counter: M might intentionally be a pair-search budget. That semantic question must be resolved before applying a platform-mechanism variant. The original source and all primary simulation data stay unchanged; no score-outcome rankings are used in this audit.
