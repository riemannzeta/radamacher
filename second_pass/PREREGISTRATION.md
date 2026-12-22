# Altruism simulations, second pass: design and decision rules

Written 2026-12-22 (UTC), before any run of the new model.

## Questions
1. Does relatedness cause helping to evolve, or does it only follow from it (Nowak, Tarnita & Wilson 2010, "NTW")?
2. When is a model that ignores relatedness as good as one that tracks it?
3. Could the first pass's statistical tools have recovered a known answer?

## Model
Sexual haploid population, N nests a season, discrete seasons.
- Each nest: a queen mated with k males. Four first-brood daughters, each inheriting the allele at random from the queen or her father.
- A daughter either stays and helps (adds b offspring to the nest's second brood) or leaves and has w offspring of her own. The queen raises f0 = 4 without help.
- Next season's queens and mates are drawn at random from all offspring.
- The helping allele is heritable. Two worlds differ in WHOSE copy decides whether a daughter stays:
  - WORKER: the daughter's own copy.
  - QUEEN: the queen's copy (NTW's "workers are robots built by the queen").
- A third world, SYNERGY, is WORKER with a benefit that appears only when at least 3 of 4 daughters stay.

## Interventions (demography b, w, group size held fixed)
- do(k): number of mates, 1, 2, 5, 20. Changes relatedness among sisters only.
- do(m): share of daughters moved to a random nest before deciding, 0, 0.5, 1. m = 1 is grouping without kinship.
- do(helping): force everyone or no one to help; measure sister relatedness.

## Outcome
b*: the b/w at which helping neither spreads nor declines.

## Predictions derived by hand
- WORKER: b* = 2 / ((1-m)(1+1/k)). k=1: 1.00; k=2: 1.33; k=5: 1.67; k=20: 1.90; m=0.5,k=1: 2.00; m=1: never.
- QUEEN: b* = 1 / (2(1-m)), flat in k. m=0.5: 1.00; m=1: never.

## Decision rules
- Relatedness causes helping, in a world, if b* rises by more than 10% from k=1 to k=20, or helping spreads at m=0 and not at m=1 for the same b.
- NTW's "relatedness does not drive it" holds, in a world, if b* moves by 10% or less under do(k) AND under do(m).
- NTW's "relatedness is a consequence" gains support if do(helping) raises sister relatedness by more than 0.05.
- A simple Hamilton rule with one fixed benefit fails if, in SYNERGY, b* depends on the starting frequency by more than 10%.
- The simulation is wrong, and nothing is concluded, if WORKER or QUEEN b* misses the hand-derived value by more than 10%.

## Method check (question 3)
Generate data sets with random b, k, m in WORKER (m, k matter) and in QUEEN with m = 0 (sister relatedness does not matter). A causal-discovery method passes if it reports a relatedness -> helping arrow in at least 80% of data sets where it exists and at most 10% where it does not.

## Model comparison (question 2)
Predict one season's change in allele frequency on held-out settings. Classes: demography only (b), kin (b x relatedness), and a flexible model. Baseline: the training mean. Regimes: relatedness held constant, and relatedness varied. A class earns a complexity comparison only if it cuts the baseline's error by at least half.
Expected: with relatedness constant, demography only matches kin; with relatedness varied, it does worse.

## Limits known in advance
A simulation of inheritance returns consequences of its assumptions. It can test whether NTW's claim follows from their premises. It cannot show what happened in ants. That needs comparative data (e.g. Hughes et al. 2008).

## Addendum, written after the main results but before running the HOST world
Liao, Rong & Queller (2015) model queen control differently: the queen of the nest where a daughter ENDS UP decides (HOST), not her birth mother (QUEEN). They found that lower relatedness then makes eusociality easier to evolve.
- HOST: the resident queen's own copy decides for every daughter now in her nest.
- Prediction derived by hand: b* = (1-m)/2, flat in k. m=0: 0.50; m=0.5: 0.25; m=1: 0, so helping spreads for any positive b.
- Check: same 10% rule for the finite thresholds; at m=1, helping must spread at b = 0.1.
