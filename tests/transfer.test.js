const { test } = require("node:test");
const assert = require("node:assert/strict");
const T = require("../transfer.js");

const level = {mode: "level", tolerance: 2};
const change = {mode: "change", tolerance: 2};

// Independent expected measurements in presentation order. The letter
// denotes the planted answer, with "f" reserved for flagged controls.
const expectedCases = {
  A: [
    [121,119,"o"], [121,123,"o"], [null,121,"u"], [121,141,"f"],
    [121,142,"r"], [null,141,"u"], [121,121,"o"], [121,140,"r"],
    [121,120,"o"], [121,132,"u"], [121,143,"r"], [121,139,"r"],
    [121,130,"u"], [121,141,"r"], [121,122,"o"], [121,121,"f"]
  ],
  B: [
    [128,148,"r"], [103,122,"r"], [128,128,"o"], [121,141,"f"],
    [140,161,"r"], [121,143,"r"], [126,137,"u"], [103,102,"o"],
    [140,141,"o"], [121,123,"o"], [101,119,"r"], [101,99,"o"],
    [121,121,"f"], [null,121,"u"], [null,141,"u"], [116,125,"u"]
  ],
  C: [
    [null,124,"u"], [124,139,"r"], [124,149,"r"], [124,126,"o"],
    [124,124,"o"], [124,144,"f"], [124,124,"f"], [124,129,"o"],
    [124,121,"o"], [124,144,"r"], [null,144,"u"], [124,141,"r"],
    [124,129,"u"], [124,139,"u"], [124,119,"o"], [124,146,"r"]
  ]
};

test("all 48 case codes identify the intended reference readings and planted answers", () => {
  const labels = {o: "offset", r: "response", u: "unresolved", f: "unresolved"};
  for (const [lab, examples] of Object.entries(expectedCases)) {
    const expected = examples.map(([before, during, label], index) => ({
      code: lab + String(index + 1).padStart(2, "0"),
      before, during, reliable: label !== "f", expected: labels[label]
    }));
    const rows = T.cases(lab);
    assert.deepEqual(rows, expected);
    rows[0].during = 0;
    rows.pop();
    assert.deepEqual(T.cases(lab), expected);
  }
});

test("prediction uses only the reference readings and reliability, with inclusive boundaries", () => {
  const reading = {
    reliable: true, before: 103, during: 122,
    get expected() { throw Error("Answer accessed"); },
    get code() { throw Error("Identifier accessed"); }
  };
  assert.equal(T.predict(level, reading), "offset");
  assert.equal(T.predict(change, reading), "response");
  for (const rule of [level, change]) {
    const reference = rule.mode === "level" ? 121 : 103;
    const infer = delta => T.predict(rule, {before: 103, during: reference + delta, reliable: true});
    for (const delta of [-2, 0, 2]) assert.equal(infer(delta), "offset");
    for (const delta of [18, 20, 22]) assert.equal(infer(delta), "response");
    for (const delta of [-3, 2.01, 10, 17.99, 23]) assert.equal(infer(delta), "unresolved");
    for (const invalid of [null, undefined, "121", NaN, Infinity, false]) {
      assert.equal(T.predict(rule, {before: invalid, during: 141, reliable: true}), "unresolved");
      assert.equal(T.predict(rule, {before: 121, during: invalid, reliable: true}), "unresolved");
    }
    for (const reliable of [false, null, undefined, 1, "true"]) {
      assert.equal(T.predict(rule, {before: 121, during: 141, reliable}), "unresolved");
    }
  }
});

test("invalid labs and rules cannot silently change the comparison", () => {
  for (const lab of ["", "a", "D", "constructor", ["A"], null]) assert.throws(() => T.cases(lab));
  for (const mode of ["levels", "Change", null, 0]) {
    assert.throws(() => T.predict({mode, tolerance: 2}, {}));
  }
  for (const tolerance of [-1, 10, 2.5, "2", false, NaN, null]) {
    assert.throws(() => T.compare("A", {mode: "level", tolerance}));
  }
});

function totals(lab, rule) {
  const {rows, ...summary} = T.compare(lab, rule);
  assert.equal(rows.length, 16);
  return summary;
}

test("development selects the smallest perfect tolerance with a level tie-break", () => {
  for (const mode of ["level", "change"]) {
    for (let tolerance = 0; tolerance <= 9; tolerance++) {
      // At 9 mmHg the mixed changes of 9 and 11 both invite a pure claim.
      const expected = [8, 12, 16, 16, 16, 16, 16, 16, 16, 14][tolerance];
      assert.equal(T.compare("A", {mode, tolerance}).correct, expected);
    }
  }
  assert.deepEqual(T.fit(), level);
  const result = T.fit();
  result.mode = "change";
  assert.deepEqual(T.fit(), level);
});

test("transfer reveals false exclusions while keeping the original baseline fixed", () => {
  const perfect = {correct: 16, falseExclusions: 0, missedOffsets: 0, unsupported: 0, deferred: 6};
  assert.deepEqual(totals("A", level), perfect);
  assert.deepEqual(totals("B", level), {
    correct: 8, falseExclusions: 2, missedOffsets: 4, unsupported: 0, deferred: 11
  });
  assert.deepEqual(totals("B", change), perfect);
  const {rows} = T.compare("B", change);
  assert.deepEqual(rows[1], {
    code: "B02", before: 103, during: 122, reliable: true, expected: "response",
    prediction: "response", baseline: "offset"
  });
  assert.deepEqual(rows.map(r => r.baseline), T.compare("B", level).rows.map(r => r.prediction));
});

test("indistinguishable mixtures limit even the best of the 20 rules", () => {
  assert.deepEqual(totals("C", change), {
    correct: 10, falseExclusions: 0, missedOffsets: 3, unsupported: 0, deferred: 12
  });
  assert.deepEqual(totals("C", {mode: "change", tolerance: 5}), {
    correct: 14, falseExclusions: 0, missedOffsets: 0, unsupported: 2, deferred: 4
  });
  for (const mode of ["level", "change"]) {
    for (let tolerance = 0; tolerance <= 9; tolerance++) {
      const {rows, correct} = T.compare("C", {mode, tolerance});
      assert.ok(correct <= 14);
      for (const [a, b] of [[1, 13], [7, 12]]) {
        assert.notEqual(rows[a].expected, rows[b].expected);
        assert.equal(rows[a].prediction, rows[b].prediction);
      }
    }
  }
});
