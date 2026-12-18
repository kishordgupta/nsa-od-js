/**
 * Registry of every detector, with its family and source.
 *
 * `fidelity` states how each class relates to its source:
 *
 * - `core`: the central published mechanism is implemented. Stopping rules,
 *   budgets and scoring are adapted to a common estimator interface.
 * - `interpretation`: only an abstract or a secondary description was
 *   available. The class implements that idea, and the details are ours.
 */

import type { BaseNSA } from "./base/nsa.js";
import { ValueError } from "./core/errors.js";
import { registerModel, registeredName } from "./core/registry.js";
import * as models from "./models/index.js";

/** Constructor of a detector. */
export type ModelClass = new (params?: Record<string, unknown>) => BaseNSA;

/** Description of one detector class. */
export interface ModelInfo {
  /** Class name. */
  readonly name: string;
  /** Group of related algorithms. */
  readonly family: string;
  /** One line on what sets the detector apart. */
  readonly summary: string;
  /** DOI of the publication, or an empty string. */
  readonly doi: string;
  /** How closely the class follows its source. */
  readonly fidelity: "core" | "interpretation";
  /** Whether `fit` uses labels of known non-self rows. */
  readonly semiSupervised: boolean;
  /** Whether the detector has `partialFit`. */
  readonly online: boolean;
  /** The class itself. */
  readonly modelClass: ModelClass;
}

type Row = [ModelClass, string, string, string, "core" | "interpretation"];

// class, family, summary, doi, fidelity
const REGISTRY = [
  [
    models.BinaryNSA,
    "binary",
    "Random strings censored by Hamming, r-contiguous or r-chunk matching",
    "10.1109/RISP.1994.296580",
    "core",
  ],
  [
    models.RChunkNSA,
    "binary",
    "Complete r-chunk detector set with feature permutations",
    "",
    "core",
  ],
  [
    models.RNSA,
    "real-valued",
    "Equal-radius detectors that migrate and age",
    "10.1023/A:1026195112518",
    "core",
  ],
  [
    models.RRNSA,
    "real-valued",
    "Monte Carlo detector count, then simulated annealing",
    "10.1007/978-3-540-45192-1_25",
    "core",
  ],
  [
    models.VDetector,
    "variable-radius",
    "Variable radii with a statistical coverage test",
    "10.1016/j.ins.2008.12.015",
    "core",
  ],
  [
    models.BoundaryVDetector,
    "variable-radius",
    "V-detector that treats edge self samples collectively",
    "",
    "interpretation",
  ],
  [
    models.IVRNSA,
    "variable-radius",
    "Skips tolerance checks for covered candidates",
    "",
    "interpretation",
  ],
  [
    models.BIORVNSA,
    "variable-radius",
    "Self-edge inhibition and detector self-inhibition",
    "10.1016/j.asoc.2015.03.031",
    "interpretation",
  ],
  [models.RENNSA, "variable-radius", "Limits pairwise detector overlap", "", "interpretation"],
  [models.GridNSA, "grid", "Empty grid cells as detectors", "10.1109/TAI.2021.3114661", "core"],
  [
    models.GFRNSA,
    "grid",
    "Grid file: candidates shared out over adaptive cells",
    "10.1016/j.knosys.2013.10.018",
    "interpretation",
  ],
  [
    models.GBRNSA,
    "grid",
    "Ordered candidate filtering and removal of contained detectors",
    "10.1155/2013/268639",
    "core",
  ],
  [
    models.MatrixNSA,
    "grid",
    "Feature-by-level matrices matched by inner product",
    "10.1109/CEC.2008.4630915",
    "interpretation",
  ],
  [
    models.FBNSA,
    "boundary",
    "Closed layer of cells around self, constant or variable size",
    "10.1016/j.asoc.2015.08.011",
    "core",
  ],
  [
    models.VORNSA,
    "boundary",
    "Detectors at Voronoi vertices of the self set",
    "10.1155/2017/3956415",
    "core",
  ],
  [
    models.ANSA,
    "adaptive",
    "Adaptive self profile and growing detectors",
    "10.1016/j.pnsc.2008.06.008",
    "interpretation",
  ],
  [
    models.AINSA,
    "adaptive",
    "Immunoregulated positions and adaptive self radii",
    "10.1109/ICCIA49625.2020.00041",
    "interpretation",
  ],
  [
    models.ORNSA,
    "robust",
    "Splits off self outliers and adds suppressor detectors",
    "10.4304/jcp.5.9.1348-1355",
    "core",
  ],
  [
    models.FtNSA,
    "robust",
    "Further training adds self detectors",
    "10.1016/j.knosys.2012.01.004",
    "core",
  ],
  [models.CBNSA, "clustering", "Tolerance against hierarchical self clusters", "", "core"],
  [
    models.HCRNSA,
    "clustering",
    "Coarse-to-fine sampling around self clusters",
    "10.2991/ijcis.2011.4.4.1",
    "core",
  ],
  [
    models.PRR2NSA,
    "clustering",
    "Dual selection: APC envelopes plus T-cell detectors",
    "10.4304/jcp.8.8.1951-1959",
    "core",
  ],
  [
    models.CNSA,
    "clustering",
    "Self clusters with fruit fly optimisation",
    "10.1007/s12652-017-0621-2",
    "interpretation",
  ],
  [
    models.DENSA,
    "density",
    "Gaussian-mixture self region, dynamic detector count",
    "10.1016/j.engappai.2016.08.014",
    "interpretation",
  ],
  [
    models.AntigenNSA,
    "density",
    "Candidates concentrated by antigen density",
    "10.1016/j.asoc.2017.09.005",
    "interpretation",
  ],
  [
    models.OptimizedNSA,
    "optimization",
    "Re-heating simulated annealing",
    "10.1016/j.proeng.2011.11.2496",
    "interpretation",
  ],
  [
    models.EvoSeedRNSA,
    "optimization",
    "Evolves the random seeds of the detector set",
    "10.1016/j.asoc.2014.01.025",
    "core",
  ],
  [
    models.NSADE,
    "optimization",
    "Differential evolution with a LOF objective",
    "10.1016/j.engappai.2013.12.001",
    "interpretation",
  ],
  [
    models.NSAPSO,
    "optimization",
    "Particle swarm with ring neighbourhoods",
    "10.1016/j.asoc.2014.05.002",
    "interpretation",
  ],
  [
    models.GANSA,
    "optimization",
    "Genetic algorithm over detector positions",
    "10.1109/SMCALS.2006.250704",
    "interpretation",
  ],
  [
    models.ClonalNSA,
    "optimization",
    "Clonal selection with receptor editing",
    "10.1109/ICSMC.2006.385120",
    "interpretation",
  ],
  [
    models.IORNSA,
    "optimization",
    "Immune optimisation in layers from far to near",
    "10.1007/s10489-014-0599-9",
    "interpretation",
  ],
  [
    models.ODNSA,
    "optimization",
    "Optimised detector radii",
    "10.1109/ICSPIS48872.2019.9066040",
    "interpretation",
  ],
  [
    models.ChaoticNSA,
    "optimization",
    "Chaotic candidate generation and local search",
    "10.1016/j.eswa.2010.01.011",
    "interpretation",
  ],
  [models.HNSAIDSA, "hybrid", "Detectors from self and from known attacks", "", "interpretation"],
  [
    models.NSAII,
    "hybrid",
    "Equal-radius self and non-self detectors that vote",
    "10.1109/TAI.2021.3114661",
    "interpretation",
  ],
  [
    models.NSNAD,
    "hybrid",
    "V-detector on a relevant feature subset",
    "10.1007/s00521-019-04396-2",
    "interpretation",
  ],
  [
    models.OALFBNSA,
    "online",
    "Boundary-fixed NSA with online learning",
    "10.1016/j.engappai.2015.12.014",
    "interpretation",
  ],
  [
    models.OALIDetector,
    "online",
    "Online interface between self and non-self",
    "",
    "interpretation",
  ],
  [
    models.NSSAC,
    "online",
    "Detectors that resize and move with feedback",
    "10.1109/INISTA.2011.5946064",
    "interpretation",
  ],
  [
    models.MNSA,
    "ensemble",
    "Several populations with co-stimulation",
    "10.1109/IDAACS.2017.8095140",
    "interpretation",
  ],
  [
    models.MultiShapeNSA,
    "shape",
    "Spheres, boxes and ellipsoids",
    "10.1109/FOCI.2007.371503",
    "interpretation",
  ],
  [models.FuzzyNSA, "shape", "Readable fuzzy rules", "10.1109/FUZZ.2003.1206605", "interpretation"],
] as unknown as Row[];

const info = new Map<string, ModelInfo>();
for (const [modelClass, family, summary, doi, fidelity] of REGISTRY) {
  const name = (Object.entries(models).find(([, value]) => value === modelClass) ?? [""])[0];
  registerModel(name, modelClass);
  const prototype = modelClass.prototype as { usesLabels: boolean; partialFit?: unknown };
  info.set(
    name,
    Object.freeze({
      name,
      family,
      summary,
      doi,
      fidelity,
      semiSupervised: prototype.usesLabels,
      online: typeof prototype.partialFit === "function",
      modelClass,
    }),
  );
}

/** Metadata for every detector, keyed by class name. */
export const MODEL_INFO: Readonly<Record<string, ModelInfo>> = Object.freeze(
  Object.fromEntries(info),
);

/** Detector classes keyed by class name. */
export const MODEL_CLASSES: Readonly<Record<string, ModelClass>> = Object.freeze(
  Object.fromEntries(Array.from(info, ([name, item]) => [name, item.modelClass])),
);

/** Names of all detectors. */
export function modelNames(): string[] {
  return Object.keys(MODEL_INFO);
}

/** Description of one detector. */
export function modelInfo(name: string): ModelInfo {
  const found = info.get(name);
  if (found === undefined) {
    throw new ValueError(
      `Unknown NSA model: ${JSON.stringify(name)}. Available: ${modelNames().join(", ")}`,
    );
  }
  return found;
}

/** Names of the options a detector accepts. */
export function parameterNames(name: string): string[] {
  return Object.keys(new (modelInfo(name).modelClass)().params);
}

/** Registered class name of a detector instance, or `undefined`. */
export function modelName(detector: object): string | undefined {
  return registeredName(detector);
}

/**
 * Create a detector by name.
 *
 * Options that other detectors accept but this one does not are ignored, so
 * one settings object can be reused across detectors. An option no detector
 * accepts throws a `TypeError`, which catches typos.
 */
export function buildModel(name: string, params: Record<string, unknown> = {}): BaseNSA {
  const accepted = new Set(parameterNames(name));
  const known = new Set(modelNames().flatMap(parameterNames));
  const unknown = Object.keys(params).filter((key) => !known.has(key));
  if (unknown.length > 0) {
    throw new TypeError(`No NSA detector accepts: ${unknown.sort().join(", ")}`);
  }
  return new (modelInfo(name).modelClass)(
    Object.fromEntries(Object.entries(params).filter(([key]) => accepted.has(key))),
  );
}
