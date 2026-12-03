# Target-gain decomposition

The replay uses the original loss groups and all original bootstrap draws, with no new fits. Net gains and intervals match the released scores to within 1e-12. Benefit is narrow delta loss minus pooled-model loss. Cost is narrow delta loss minus wide delta loss. Net is benefit less cost. Each between-target contrast uses the original draws jointly. QuantumPioneer units are squared error normalized by training target variance. EnzymeMap units are group-weighted error fractions.
