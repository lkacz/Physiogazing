/* Run with Node. The strategies receive only the observations they request. */
"use strict";
const assert = require("node:assert/strict");
const V = require("./evidence.js");
const appraisal = require("./appraisal.js");
const pressure = require("./transfer.js");
const names = ["Uncorrected repeat", "Clocks only", "Both checks"];
const strategies = [
  {checks:["repeat"], solve:({results})=>({decision:"response", residual:results.repeat.change})},
  {checks:["clock"], solve:({results,estimatedDelays})=>V.diagnose(estimatedDelays,results)},
  {checks:["clock","replay"], solve:({results,estimatedDelays})=>V.diagnose(estimatedDelays,results)}
];
function benchmark(n=64) {
  const tables = names.map(method=>({method,decided:0,correctCause:0,forecastHits:0,
    artifactOverclaims:0,unsupported:0,correctAbstentions:0}));
  for (let i=1;i<=n;i++) {
    let first;
    for (const world of V.worlds) {
      const r=V.build(i,world);
      const observation=V.packet(r,"same",["repeat"]);
      if (first) assert.deepEqual(observation,first);
      else first=observation;
      for (const [j,method] of strategies.entries()) {
        const {decision,residual}=method.solve(V.packet(r,"example",method.checks));
        const score=V.grade(r,method.checks,decision,residual);
        const row=tables[j], decided=decision!=="unresolved";
        row.decided+=Number(decided);
        if (r.target==="unresolved") {
          row.unsupported+=Number(decided);
          row.correctAbstentions+=Number(!decided);
        } else {
          // Count correctness even without the evidence required by the UI.
          row.correctCause+=Number(decision===r.target);
          row.forecastHits+=Number(score.forecast===true);
          row.artifactOverclaims+=Number(r.target==="artifact" && ["response","mixed"].includes(decision));
        }
      }
    }
  }
  return {groups:n,total:6*n,identifiable:4*n,recordingOnly:2*n,ambiguous:2*n,tables};
}
if (require.main===module) {
  const {tables,...counts}=benchmark();
  console.log("Generated observations shared across alternatives",counts);
  console.table(tables);
  const alignment=[100,0,-100].map(setting=>{
    const {transfer}=appraisal.experiment(setting);
    const [hr,index,ideal]=transfer.map(x=>x.matches);
    return {setting,hr,index,ideal,outOf:200};
  });
  console.log("Same simulated test group under three movement associations");
  console.table(alignment);
  const fitted = pressure.fit();
  console.log("Pressure rules tested on the same 16 synthetic cases per lab");
  console.table([fitted, {mode:"change",tolerance:2}, {mode:"change",tolerance:5}].flatMap(rule =>
    ["A","B","C"].map(lab=>{
      const {correct,falseExclusions,missedOffsets,unsupported,deferred}=pressure.compare(lab, rule);
      return {lab, ...rule, correct, falseExclusions, missedOffsets, unsupported, deferred};
    })));
}
module.exports={benchmark};
