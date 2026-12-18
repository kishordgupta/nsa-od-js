# Algorithms

Every detector is a class exported by `nsa-od`. The API reference of each class gives its options, fitted properties and full reference.

## How close each class is to its paper

- **core**: the central published mechanism is implemented. Stopping rules, budgets and scoring are adapted to one common interface.
- **interpretation**: we only had an abstract or a secondary description, mainly the [TAI review](https://doi.org/10.1109/TAI.2021.3114661). The class implements that idea and the details are ours.

No class is a line-by-line reproduction. Do not report results from these classes as results of the original papers.

`y` means that `fit(X, y)` uses labels (1 = known non-self). `online` means the class has `partialFit`.

## Binary

| Class       | Mechanism                                                            | Fidelity | Extras | Source                                                           |
| ----------- | -------------------------------------------------------------------- | -------- | ------ | ---------------------------------------------------------------- |
| `BinaryNSA` | Random strings censored by Hamming, r-contiguous or r-chunk matching | core     |        | [Forrest et al., 1994](https://doi.org/10.1109/RISP.1994.296580) |
| `RChunkNSA` | Complete r-chunk detector set with feature permutations              | core     |        | Balthrop et al., 2002                                            |

## Real-valued

| Class   | Mechanism                                            | Fidelity | Extras | Source                                                                 |
| ------- | ---------------------------------------------------- | -------- | ------ | ---------------------------------------------------------------------- |
| `RNSA`  | Equal-radius detectors that migrate and age          | core     |        | [Gonzalez and Dasgupta, 2003](https://doi.org/10.1023/A:1026195112518) |
| `RRNSA` | Monte Carlo detector count, then simulated annealing | core     |        | [Gonzalez et al., 2003](https://doi.org/10.1007/978-3-540-45192-1_25)  |

## Variable-radius

| Class               | Mechanism                                             | Fidelity       | Extras | Source                                                             |
| ------------------- | ----------------------------------------------------- | -------------- | ------ | ------------------------------------------------------------------ |
| `VDetector`         | Variable radii with a statistical coverage test       | core           |        | [Ji and Dasgupta, 2009](https://doi.org/10.1016/j.ins.2008.12.015) |
| `BoundaryVDetector` | V-detector that treats edge self samples collectively | interpretation |        | Ji et al., 2005                                                    |
| `IVRNSA`            | Skips tolerance checks for covered candidates         | interpretation |        | Wu and Zheng, 2012                                                 |
| `BIORVNSA`          | Self-edge inhibition and detector self-inhibition     | interpretation |        | [Cui et al., 2015](https://doi.org/10.1016/j.asoc.2015.03.031)     |
| `RENNSA`            | Limits pairwise detector overlap                      | interpretation |        | Ren et al., 2020                                                   |

## Grid

| Class       | Mechanism                                                      | Fidelity       | Extras | Source                                                               |
| ----------- | -------------------------------------------------------------- | -------------- | ------ | -------------------------------------------------------------------- |
| `GridNSA`   | Empty grid cells as detectors                                  | core           |        | [Gupta and Dasgupta, 2022](https://doi.org/10.1109/TAI.2021.3114661) |
| `GFRNSA`    | Grid file: candidates shared out over adaptive cells           | interpretation |        | [Chen et al., 2014](https://doi.org/10.1016/j.knosys.2013.10.018)    |
| `GBRNSA`    | Ordered candidate filtering and removal of contained detectors | core           |        | [Zhang et al., 2013](https://doi.org/10.1155/2013/268639)            |
| `MatrixNSA` | Feature-by-level matrices matched by inner product             | interpretation |        | [Yi et al., 2008](https://doi.org/10.1109/CEC.2008.4630915)          |

## Boundary

| Class    | Mechanism                                                    | Fidelity | Extras | Source                                                        |
| -------- | ------------------------------------------------------------ | -------- | ------ | ------------------------------------------------------------- |
| `FBNSA`  | Closed layer of cells around self, constant or variable size | core     |        | [Li et al., 2015](https://doi.org/10.1016/j.asoc.2015.08.011) |
| `VORNSA` | Detectors at Voronoi vertices of the self set                | core     |        | [Zhu et al., 2017](https://doi.org/10.1155/2017/3956415)      |

## Adaptive

| Class   | Mechanism                                         | Fidelity       | Extras | Source                                                               |
| ------- | ------------------------------------------------- | -------------- | ------ | -------------------------------------------------------------------- |
| `ANSA`  | Adaptive self profile and growing detectors       | interpretation |        | [Zeng et al., 2009](https://doi.org/10.1016/j.pnsc.2008.06.008)      |
| `AINSA` | Immunoregulated positions and adaptive self radii | interpretation |        | [Deng and Yang, 2020](https://doi.org/10.1109/ICCIA49625.2020.00041) |

## Robust

| Class   | Mechanism                                              | Fidelity | Extras | Source                                                            |
| ------- | ------------------------------------------------------ | -------- | ------ | ----------------------------------------------------------------- |
| `ORNSA` | Splits off self outliers and adds suppressor detectors | core     |        | [Li et al., 2010](https://doi.org/10.4304/jcp.5.9.1348-1355)      |
| `FtNSA` | Further training adds self detectors                   | core     |        | [Gong et al., 2012](https://doi.org/10.1016/j.knosys.2012.01.004) |

## Clustering

| Class     | Mechanism                                           | Fidelity       | Extras | Source                                                              |
| --------- | --------------------------------------------------- | -------------- | ------ | ------------------------------------------------------------------- |
| `CBNSA`   | Tolerance against hierarchical self clusters        | core           |        | Chen et al., 2013                                                   |
| `HCRNSA`  | Coarse-to-fine sampling around self clusters        | core           |        | [Chen et al., 2011](https://doi.org/10.2991/ijcis.2011.4.4.1)       |
| `PRR2NSA` | Dual selection: APC envelopes plus T-cell detectors | core           |        | [Zheng et al., 2013](https://doi.org/10.4304/jcp.8.8.1951-1959)     |
| `CNSA`    | Self clusters with fruit fly optimisation           | interpretation |        | [Chikh and Chikhi, 2019](https://doi.org/10.1007/s12652-017-0621-2) |

## Density

| Class        | Mechanism                                            | Fidelity       | Extras | Source                                                                    |
| ------------ | ---------------------------------------------------- | -------------- | ------ | ------------------------------------------------------------------------- |
| `DENSA`      | Gaussian-mixture self region, dynamic detector count | interpretation |        | [Fouladvand et al., 2017](https://doi.org/10.1016/j.engappai.2016.08.014) |
| `AntigenNSA` | Candidates concentrated by antigen density           | interpretation |        | [Yang et al., 2017](https://doi.org/10.1016/j.asoc.2017.09.005)           |

## Optimization

| Class          | Mechanism                                      | Fidelity       | Extras | Source                                                                      |
| -------------- | ---------------------------------------------- | -------------- | ------ | --------------------------------------------------------------------------- |
| `OptimizedNSA` | Re-heating simulated annealing                 | interpretation |        | [Xu et al., 2011](https://doi.org/10.1016/j.proeng.2011.11.2496)            |
| `EvoSeedRNSA`  | Evolves the random seeds of the detector set   | core           |        | [Zhang and Luo, 2014](https://doi.org/10.1016/j.asoc.2014.01.025)           |
| `NSADE`        | Differential evolution with a LOF objective    | interpretation |        | [Idris et al., 2014](https://doi.org/10.1016/j.engappai.2013.12.001)        |
| `NSAPSO`       | Particle swarm with ring neighbourhoods        | interpretation |        | [Idris and Selamat, 2014](https://doi.org/10.1016/j.asoc.2014.05.002)       |
| `GANSA`        | Genetic algorithm over detector positions      | interpretation |        | [Gao et al., 2006](https://doi.org/10.1109/SMCALS.2006.250704)              |
| `ClonalNSA`    | Clonal selection with receptor editing         | interpretation |        | [Gao et al., 2006](https://doi.org/10.1109/ICSMC.2006.385120)               |
| `IORNSA`       | Immune optimisation in layers from far to near | interpretation |        | [Xiao et al., 2015](https://doi.org/10.1007/s10489-014-0599-9)              |
| `ODNSA`        | Optimised detector radii                       | interpretation |        | [Selahshoor et al., 2019](https://doi.org/10.1109/ICSPIS48872.2019.9066040) |
| `ChaoticNSA`   | Chaotic candidate generation and local search  | interpretation |        | [Aydin et al., 2010](https://doi.org/10.1016/j.eswa.2010.01.011)            |

## Hybrid

| Class      | Mechanism                                          | Fidelity       | Extras | Source                                                                   |
| ---------- | -------------------------------------------------- | -------------- | ------ | ------------------------------------------------------------------------ |
| `HNSAIDSA` | Detectors from self and from known attacks         | interpretation | y      | Chikh and Chikhi, 2014                                                   |
| `NSAII`    | Equal-radius self and non-self detectors that vote | interpretation | y      | [Gupta and Dasgupta, 2022](https://doi.org/10.1109/TAI.2021.3114661)     |
| `NSNAD`    | V-detector on a relevant feature subset            | interpretation | y      | [Belhadj Aissa et al., 2020](https://doi.org/10.1007/s00521-019-04396-2) |

## Online

| Class          | Mechanism                                    | Fidelity       | Extras    | Source                                                                    |
| -------------- | -------------------------------------------- | -------------- | --------- | ------------------------------------------------------------------------- |
| `OALFBNSA`     | Boundary-fixed NSA with online learning      | interpretation | y, online | [Li et al., 2016](https://doi.org/10.1016/j.engappai.2015.12.014)         |
| `OALIDetector` | Online interface between self and non-self   | interpretation | y, online | Li et al., 2015                                                           |
| `NSSAC`        | Detectors that resize and move with feedback | interpretation | y, online | [Fakhari and Moghadam, 2011](https://doi.org/10.1109/INISTA.2011.5946064) |

## Ensemble

| Class  | Mechanism                               | Fidelity       | Extras | Source                                                                   |
| ------ | --------------------------------------- | -------------- | ------ | ------------------------------------------------------------------------ |
| `MNSA` | Several populations with co-stimulation | interpretation |        | [Pamukov and Poulkov, 2017](https://doi.org/10.1109/IDAACS.2017.8095140) |

## Shape

| Class           | Mechanism                     | Fidelity       | Extras | Source                                                                |
| --------------- | ----------------------------- | -------------- | ------ | --------------------------------------------------------------------- |
| `MultiShapeNSA` | Spheres, boxes and ellipsoids | interpretation |        | [Balachandran et al., 2007](https://doi.org/10.1109/FOCI.2007.371503) |
| `FuzzyNSA`      | Readable fuzzy rules          | interpretation |        | [Gomez et al., 2003](https://doi.org/10.1109/FUZZ.2003.1206605)       |

## Scores

Features are scaled to [0, 1] on the self samples, and detectors live in that box expanded by `samplingMargin`. For spherical detectors the score is

```text
score(x) = max over detectors j of (radius_j - distance(x, center_j))
```

A positive score means a detector recognises `x` as non-self. A point outside the box is always non-self. Other shapes use the matching signed margin.

- `predict` compares the score with `threshold`. `contamination` places it on scores that the training rows get from detectors generated without them (`calibrationFolds`), so about that share of new normal data is flagged.
- `isNonself` compares it with 0, the native negative selection decision. It ignores `contamination`.

Detectors tolerate every self sample, so training scores are at most 0. The exceptions are `ORNSA`, which may flag training outliers, and `MNSA`, whose populations each see part of the data.

## Not implemented

The review names these too. They are left out because the available descriptions do not define a distinct, testable mechanism, or because the mechanism is outside this package's scope:

- neural-network NSA (Gao et al., 2007) and the state-graph NSA
- antigen-space triangulation (Fan et al., 2019); `VORNSA` covers the closely related dual geometry
- op-RDVD and NSALG
- the MapReduce version of VorNSA and the Hadoop detector sizing
- the two-dimensional deterministic lattice of Barontini et al. (2019); `FBNSA` is the deterministic option here
