/* Synthetic pressure transfer exercise. All measurements are in mmHg. */
(function (root) {
  "use strict";

  const primary = {before: 121, during: 141};
  const step = primary.during - primary.before;
  const baseline = {mode: "level", tolerance: 2};

  // Each pair shares a reference sensor bias and an error in measured change.
  // Stable presentation orders keep the case codes fixed across runs.
  const labs = {
    A: {
      pairs: [[0,-2], [0,-1], [0,0], [0,1], [0,2]],
      mixed: [[0,-1], [0,1]],
      order: [0,8,12,15,7,14,4,3,2,11,9,1,10,5,6,13]
    },
    B: {
      pairs: [[-20,-2], [-18,-1], [7,0], [19,1], [0,2]],
      mixed: [[-5,-1], [5,1]],
      order: [5,3,4,15,7,9,11,2,6,8,1,0,13,12,14,10]
    },
    C: {
      pairs: [[3,0], [3,2], [3,-3], [3,5], [3,-5]],
      mixed: [[3,-5], [3,5]],
      order: [12,9,7,2,0,15,13,6,4,1,14,5,10,11,8,3]
    }
  };

  function cases(lab) {
    if (!["A","B","C"].includes(lab)) throw Error("Choose lab A, B or C.");
    const {pairs, mixed, order} = labs[lab];
    const examples = [];
    function measure(bias, error, rise, expected) {
      const before = primary.before + bias;
      examples.push({before, during: before + rise + error, reliable: true, expected});
    }
    for (const [bias, error] of pairs) {
      measure(bias, error, 0, "offset");
      measure(bias, error, step, "response");
    }
    // Half the apparent rise is real. Neither pure explanation is sufficient.
    for (const [bias, error] of mixed) measure(bias, error, step / 2, "unresolved");

    // Incomplete or flagged readings can resemble either explanation.
    const before = primary.before + (lab === "C" ? 3 : 0);
    for (const during of [before, before + step]) {
      examples.push({before: null, during, reliable: true, expected: "unresolved"});
      examples.push({before, during, reliable: false, expected: "unresolved"});
    }
    return order.map((index, i) => ({
      code: lab + String(i + 1).padStart(2, "0"), ...examples[index]
    }));
  }

  function predict(rule, evidence) {
    if (!rule || !["level","change"].includes(rule.mode) ||
        !Number.isInteger(rule.tolerance) || rule.tolerance < 0 || rule.tolerance > 9) {
      throw Error("Choose level or change and a whole tolerance from 0 to 9.");
    }
    if (!evidence || evidence.reliable !== true ||
        !Number.isFinite(evidence.before) || !Number.isFinite(evidence.during)) {
      return "unresolved";
    }
    // Level anchors both hypotheses to the primary baseline. Change uses
    // the reference's own baseline, cancelling a constant device bias.
    const origin = rule.mode === "level" ? primary.before : evidence.before;
    const distance = evidence.during - origin;
    const offset = Math.abs(distance) <= rule.tolerance;
    const response = Math.abs(distance - step) <= rule.tolerance;
    if (offset === response) return "unresolved";
    return offset ? "offset" : "response";
  }

  function compare(lab, rule) {
    const rows = cases(lab).map(item => ({
      ...item, prediction: predict(rule, item), baseline: predict(baseline, item)
    }));
    const count = matches => rows.filter(matches).length;
    return {
      rows,
      correct: count(r => r.expected === r.prediction),
      falseExclusions: count(r => r.expected === "response" && r.prediction === "offset"),
      missedOffsets: count(r => r.expected === "offset" && r.prediction !== "offset"),
      unsupported: count(r => r.expected === "unresolved" && r.prediction !== "unresolved"),
      deferred: count(r => r.prediction === "unresolved")
    };
  }

  function fit() {
    // Select on A alone. Every candidate sees the same 16 observations.
    const candidates = [];
    for (const mode of ["level", "change"]) {
      for (let tolerance = 0; tolerance <= 9; tolerance++) {
        const rule = {mode, tolerance};
        const {correct, falseExclusions, unsupported} = compare("A", rule);
        candidates.push({rule, correct, falseExclusions, unsupported});
      }
    }
    candidates.sort((a, b) =>
      b.correct - a.correct ||
      a.falseExclusions - b.falseExclusions ||
      a.unsupported - b.unsupported ||
      a.rule.tolerance - b.rule.tolerance ||
      Number(a.rule.mode === "change") - Number(b.rule.mode === "change")
    );
    return candidates[0].rule;
  }

  const api = {cases, predict, compare, fit};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PressureTransfer = api;
})(globalThis);
