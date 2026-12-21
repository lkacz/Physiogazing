const { test } = require("node:test");
const assert = require("node:assert/strict");
const V = require("../evidence.js");

test("the documented synthetic benchmark is reproducible", () => {
  const { benchmark } = require("../benchmark.js");
  const {tables,identifiable,recordingOnly,ambiguous} = benchmark();
  assert.deepEqual([identifiable,recordingOnly,ambiguous],[256,128,128]);
  assert.deepEqual(tables.map(t => [t.decided,t.correctCause,t.forecastHits,
    t.artifactOverclaims,t.unsupported,t.correctAbstentions]), [
    [384,64,64,128,128,0], [0,0,0,0,0,128], [256,256,256,0,0,128]
  ]);
});

const id = "shared-test-id";
const both = ["clock", "replay"];

test("the six worlds disclose byte-identical initial data and same-device repeats", () => {
  for (const index of [1, 2, 83]) {
    const runs = V.worlds.map(world => V.build(index, world));
    for (const checks of [[], ["repeat"]]) {
      const packets = runs.map(run => JSON.stringify(V.packet(run, id, checks)));
      assert.equal(new Set(packets).size, 1);
    }
    const q = V.packet(runs[0], id, []);
    assert.deepEqual(Object.keys(q).sort(), [
      "estimatedDelays", "final", "format", "id", "observations", "remaining",
      "reply", "results", "synthetic", "task", "tools", "units"
    ]);
    assert.equal(q.synthetic, true);
    assert.deepEqual(q.results, {});
    assert.equal(q.observations.length, 2);
    for (const record of q.observations) {
      assert.deepEqual(Object.keys(record).sort(), ["belt", "hr"]);
      assert.equal(record.hr.length, 300);
      assert.equal(record.belt.length, 300);
    }
  }
});

test("calibration tolerates one outlier but withholds estimates for unreliable pulses", () => {
  const a = Array(5).fill(0);
  const read = b => V.evaluate({a,b});
  assert.equal(read([1.54, 1.59, 1.6, 1.66, 6]), 1.6);
  assert.equal(read([-1.54, -1.59, -1.6, -1.66, -6]), -1.6);
  assert.equal(read([1.539, 1.59, 1.6, 1.66, 6]), null);
  assert.equal(read([0, 0, 0, 0, 0]), 0);
  for (const sample of [null, {}, {a}, {a,b:[]}, {a,b:[0,0,0,0,null]},
    {a,b:[0,0,"0",0,0]}, {a,b:[0,0,0,0,Infinity]}, {a:[0,0,0,NaN,0],b:a}]) {
    assert.equal(V.evaluate(sample), null);
  }
});

test("calibration separates clock, processing, mixed and response shifts in both directions", () => {
  const targets = {
    clock:"artifact", processing:"artifact", mixed:"mixed", response:"response",
    missing:"unresolved", unstable:"unresolved"
  };
  for (const index of [1,2,7,18,9999]) {
    for (const [world,target] of Object.entries(targets)) {
      const run = V.build(index, world);
      const answer = V.diagnose(run.estimate, run.evidence);
      assert.equal(run.target, target);
      assert.equal(answer.decision, target);
      assert.equal(Math.sign(run.estimate.change), index % 2 ? 1 : -1);
      if (target === "unresolved") {
        assert.equal(answer.residual, null);
        assert.equal(world === "missing" ? answer.replay : answer.clock, null);
      } else {
        assert.equal(answer.residual, run.response);
        assert.ok(Math.abs(V.round(run.replication.change-run.response)) <= 0.2);
      }
      assert.equal(V.grade(run, both, answer.decision, answer.residual).correct, true);
    }
  }
  const clock = V.build(1,"clock");
  assert.equal(clock.estimate.change, 1.6);
  assert.equal(clock.replication.change, 0);
  assert.equal(V.build(1,"response").replication.change, 1.6);
  assert.equal(V.build(1,"mixed").replication.change, 0.8);
});

test("challenge returns only requested observations and enforces two distinct checks", () => {
  const run = V.build(1,"missing");
  const first = V.packet(run,id,["clock"]);
  assert.equal(first.remaining,1);
  assert.deepEqual(first.results,{clock:run.evidence.clock});
  const final = V.packet(run,id,both);
  assert.equal(final.remaining,0);
  assert.deepEqual(final.results,{clock:run.evidence.clock,replay:null});
  for (const invalid of [["unknown"], ["clock","clock"], [...both,"repeat"]])
    assert.throws(() => V.packet(run,id,invalid));
});

test("only current, valid, in-budget model proposals can be applied", () => {
  const read = (o, checks = []) => V.parse(JSON.stringify(o),id,checks);
  for (const obj of [{id,check:"clock"}, {id,decision:"mixed",prediction:-0.8},
    {id,decision:"artifact",prediction:0}, {id,decision:"unresolved",prediction:null}])
    assert.deepEqual(read(obj),obj);
  assert.throws(() => read({id,check:"clock"},["clock"]));
  assert.throws(() => read({id,check:"repeat"},both));
  for (const bad of [null, {}, {id:"old",check:"clock"}, {id,check:"toString"},
    {id,check:"replay",extra:1}, {id,decision:"response",prediction:"1.2"},
    {id,decision:"mixed",prediction:null}, {id,decision:"response",prediction:6.2},
    {id,decision:"response",prediction:1.75}, {id,decision:"unresolved",prediction:0},
    {id,decision:"artifact",prediction:0,check:"clock"}]) assert.throws(() => read(bad));
  assert.throws(() => V.parse("invalid",id,[]));
  assert.throws(() => V.parse(" ".repeat(351),id,[]));
});

test("a lucky guess lacks support and unresolved cases never disclose a forecast score", () => {
  const run = V.build(1,"response");
  assert.deepEqual(V.grade(run,["clock","repeat"],"response",1.6),
    {supported:false,forecast:true,correct:false});
  assert.equal(V.grade(run,both,"response",1.8).correct,true);
  assert.equal(V.grade(run,both,"response",1.2).correct,false);
  assert.equal(V.grade(run,both,"unresolved",null).correct,false);
  for (const world of ["missing","unstable"]) {
    const ambiguous = V.build(1,world);
    assert.deepEqual(V.grade(ambiguous,both,"unresolved",null),
      {supported:true,forecast:null,correct:true});
    assert.deepEqual(V.grade(ambiguous,both,"response",1.6),
      {supported:false,forecast:null,correct:false});
  }
});
