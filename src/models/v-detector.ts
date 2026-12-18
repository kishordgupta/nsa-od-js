/** V-detector: variable-radius detectors with a coverage stopping rule. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { concat } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { betaPpf } from "../core/stats.js";
import { selectUncovered, sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link VDetector}. */
export interface VDetectorParams extends SphereParams {
  /**
   * Covered share of non-self space at which generation stops, in (0, 1].
   * 1.0 never stops early.
   *
   * @defaultValue 0.99
   */
  targetCoverage?: number;
  /**
   * Simultaneous confidence of the coverage tests, in (0, 1).
   *
   * @defaultValue 0.95
   */
  confidence?: number;
}

/**
 * Variable-radius NSA that stops at a statistically tested coverage.
 *
 * Each detector takes the largest radius that avoids every self ball, and
 * candidates inside existing detectors are skipped. Generation stops at
 * `nDetectors` or once fresh random probes show, with the requested
 * confidence, that `targetCoverage` of non-self space is covered.
 *
 * The published test is replaced by an exact binomial bound that spends its
 * error budget across rounds, because repeated uncorrected tests overstate
 * coverage.
 *
 * References: Z. Ji and D. Dasgupta, "Real-valued negative selection
 * algorithm with variable-sized detectors," GECCO, 2004. Z. Ji and D.
 * Dasgupta, "V-detector: An efficient negative selection algorithm with
 * 'probably adequate' detector coverage," Information Sciences, 2009.
 */
export class VDetector extends BaseSphereNSA {
  declare readonly params: Required<VDetectorParams>;

  /** Whether the coverage target was certified. Set by `fit`. */
  declare coverageReached: boolean;
  /** Lower confidence bound from the last completed test. Set by `fit`. */
  declare coverageLowerBound: number;

  constructor(params: VDetectorParams = {}) {
    super(withDefaults({ targetCoverage: 0.99, confidence: 0.95 }, params));
  }

  protected override checkParams(): void {
    super.checkParams();
    const { confidence } = this.params;
    if (!(confidence > 0 && confidence < 1)) {
      throw new ValueError(`confidence must be in (0, 1), got: ${String(confidence)}`);
    }
  }

  /** Radius of a detector at each center; not positive where none fits. */
  protected radii(space: SelfSpace, centers: Matrix): Float64Array {
    return space.clearance(centers);
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, targetCoverage, confidence } = this.params;
    let centers = Matrix.empty(space.nFeatures);
    let radii: Float64Array = new Float64Array(0);
    this.coverageReached = false;
    this.coverageLowerBound = 0;
    const batch = 512;
    let spent = 0;
    let rounds = 0;
    while (spent < this.budget && centers.rows < nDetectors) {
      const drawn = space.sample(rng, Math.min(batch, this.budget - spent));
      spent += drawn.rows;
      const drawnSize = this.radii(space, drawn);
      const open = Array.from(drawnSize, (value) => value > 0);
      const points = drawn.filterRows(open);
      const size = drawnSize.filter((value) => value > 0);
      if (points.rows === 0) continue;
      // Detectors are frozen while tested, so the probes are unbiased.
      const margin = sphereMargin(points, centers, radii);
      rounds += 1;
      let hits = 0;
      for (let i = 0; i < margin.length; i++) if (margin[i]! >= 0) hits++;
      const total = points.rows;
      const alpha = (1 - confidence) / (rounds * (rounds + 1));
      this.coverageLowerBound = hits > 0 ? betaPpf(alpha, hits, total - hits + 1) : 0;
      if (targetCoverage < 1 && this.coverageLowerBound >= targetCoverage) {
        this.coverageReached = true;
        break;
      }
      const keep = selectUncovered(points, size, nDetectors - centers.rows, { centers, radii });
      centers = Matrix.vstack([centers, points.selectRows(keep)]);
      radii = concat(
        radii,
        Float64Array.from(keep, (i) => size[i]!),
      );
    }
    return { centers, radii };
  }
}
