const { test } = require("node:test");
const assert = require("node:assert/strict");
const E = require("../engine.js");

test("deterministic signals have matched means and independent realizations", () => {
  const x = E.makeCase();
  assert.deepEqual(x.observed, E.makeCase().observed);
  assert.notDeepEqual(x.observed, x.pair(1));
  assert.notDeepEqual(x.observed, E.makeCase(2).observed);
  for (const {belt,hr} of x.observed) {
    assert.equal(belt.length,300);
    assert.equal(hr.length,300);
    assert.ok(Math.abs(E.mean(hr) - 72) < 1e-6);
    assert.ok(Math.abs(E.mean(hr.map(v => (v-72)**2)) - 16) < 1e-5);
  }
  assert.throws(() => E.makeCase(-1));
});

test("positive shifts mean later heart response, with no samples wrapped", () => {
  const belt = Array.from({length:300},(_,i) => Math.sin(i**2 / 29));
  for (const k of [-15,-4,0,9,15]) {
    const hr = belt.map((_,i) => belt[i-k] ?? 100);
    assert.equal(E.peak({belt,hr}),k);
    assert.ok(Math.abs(1-E.correlation({belt,hr},k))<1e-9);
  }
  assert.throws(() => E.correlation({belt,hr:belt},16));
  assert.throws(() => E.correlation({belt,hr:Array(300).fill(0)},1));
});

test("the first timing example replicates while controls do not match its change", () => {
  const x = E.makeCase();
  const predicted = x.observed.map(E.peak);
  assert.deepEqual(predicted,[4,12]);
  const result = E.check(x,predicted);
  assert.equal(result.change,1.6);
  assert.equal(result.repeat.matches,24);
  assert.equal(result.control.matches,0);
  assert.equal(E.check(x,[0,0]).control.matches,24);
  assert.deepEqual(result.repeat, E.check(x,[5,13]).repeat);
  assert.throws(() => E.check(x,[0,-17]));
  const reversed = E.makeCase(2);
  assert.ok(E.check(reversed,reversed.observed.map(E.peak)).change<0);
});

test("model handoff limits exposed fields and accepts only valid delays or abstention", () => {
  const x = E.makeCase(), q = E.packet(x);
  assert.deepEqual(Object.keys(q).sort(), ["a","b","example","format","prompt","sampleHz","synthetic","units"]);
  assert.deepEqual(Object.keys(q.a).sort(),["belt","hr"]);
  const read = obj => E.readProposal(x,JSON.stringify(obj));
  assert.deepEqual(read({example:1,a:-3,b:2.4}),[-15,12]);
  assert.equal(read({example:1,a:null,b:null}),null);
  for (const obj of [null,{}, {example:2,a:0,b:2}, {example:1,a:"2",b:1},
    {example:1,a:2.11,b:1},{example:1,a:1,b:30},{example:1,a:0,b:0,run:"x"}]) {
    assert.throws(() => read(obj));
  }
  assert.throws(()=>E.readProposal(x,"invalid"));
});

test("each event predictor has zero individual association with the target", () => {
  for (const i of [1,2,7,10,99]) {
    const data = E.challenge(E.makeCase(i));
    assert.notDeepEqual(data.train,data.test);
    for (const group of [data.train,data.test,data.control]) {
      assert.equal(group.length,64);
      assert.equal(E.mean(group.map(row=>row.at(-1))),0);
      for (let j=0;j<E.signals.length;j++) {
        assert.equal(E.mean(group.map(row=>row[j])),0);
        assert.equal(E.mean(group.map(row=>row[j]*row.at(-1))),0);
      }
    }
    const result = E.benchmark(data);
    assert.equal(result.test,48);
    assert.equal(result.control,32);
    const copy = {...data,test:data.test.map(row=>[...row.slice(0,-1),-row.at(-1)])};
    assert.equal(E.benchmark(copy).rule,result.rule);
    assert.equal(E.benchmark(copy).test,16);
  }
});

test("no test input combination appears in training", () => {
  const q = E.task(E.challenge(E.makeCase()));
  const train = new Set(q.train.map(row => row.slice(0,-1).join()));
  const test = new Set(q.test.map(row => row.join()));
  assert.equal(train.size,16);
  assert.equal(test.size,16);
  for (const pattern of test) assert(!train.has(pattern));
});

test("manual discovery rules score on the selected set with the specified direction", () => {
  const data = E.challenge(E.makeCase());
  assert.equal(E.ruleScore(data.train,2,3,1),48);
  assert.equal(E.ruleScore(data.test,3,2,1),48);
  assert.equal(E.ruleScore(data.control,2,3,1),32);
  assert.equal(E.ruleScore(data.test,2,3,-1),16);
  assert.throws(() => E.ruleScore(data.train,2,2,1));
  assert.throws(() => E.ruleScore(data.train,0,5,1));
});

test("event handoff withholds labels, handles abstention and rejects malformed predictions", () => {
  const data = E.challenge(E.makeCase());
  const task = E.task(data);
  assert.deepEqual(Object.keys(task).sort(),["columns","example","format","question","synthetic","test","train","trainColumns"]);
  assert.ok(task.test.every(r=>r.length===5));
  const score = (predictions, example=1) => E.scoreReply(data,JSON.stringify({example,predictions}));
  assert.equal(score("+".repeat(64)),32);
  assert.equal(score(null),null);
  assert.throws(()=>score("+".repeat(64),2));
  assert.throws(()=>score("x".repeat(64)));
  assert.throws(()=>score("+".repeat(63)));
  assert.throws(()=>score(["+".repeat(64)]));
});
