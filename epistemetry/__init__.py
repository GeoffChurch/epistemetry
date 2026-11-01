"""epistemetry -- measurement under disagreement and uncertainty, in six parts.

- ``epistemetry.stats``: shrinkage priors (penalized-complexity, beta pooling), the joint prior on variance shares,
  model checks (calibration, log score, stability across starts, PIT, grouped held-out folds), a no-U-turn sampler
  and its convergence diagnostics.
- ``epistemetry.panel``: many disagreeing instruments over the same items -> per item a score, a confidence and a
  conflict; and how many independent instruments a panel really has.
- ``epistemetry.models``: latent Gaussian models over declared factors -- attributes, implications and a tree, factors
  with a kernel per (factor, attribute), fixed effects, and the design they compile to over a caller's units, with
  its aliasing readout.
- ``epistemetry.ratings``: the joint pairwise rating model (items, judges, their offsets), its sampled posterior, and
  choosing the comparisons that most reduce a target's uncertainty.
- ``epistemetry.design``: sequential decisions -- a Gaussian belief over units read through declared measurements,
  the value of an action per unit cost, batches for parallel capacity, replayable stopping rules, recalibration
  from held-out errors, and honest inference beside adaptive decisions.
- ``epistemetry.viz``: a belief's slice -- each unit's posterior centre and interval along an axis, by series and
  panel, with the observations as points -- as a table, an HTML page or a vector figure, and the ``epistemetry plot``
  verb that draws one from a spec.

``stats`` sits under the other five, and ``models`` under ``ratings``; no other part imports another
(``tests/test_layout.py``). ``ratings`` needs scipy, and ``models`` will for its inference Strategies; importing
``stats``, ``panel``, ``design`` or ``viz`` loads numpy alone (``viz``'s matplotlib renderer is under the optional ``viz``
extra). ``panel`` re-exports its public names
(``from epistemetry.panel import Consensus``); the other parts are imported by module
(``from epistemetry.ratings.pairwise import fit``, ``from epistemetry.design.decide import kg_star``).
"""
