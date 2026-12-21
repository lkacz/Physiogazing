const {test} = require("node:test");
const assert = require("node:assert/strict");
const {cohort,fit,evaluate,experiment} = require("../appraisal.js");

test("the assigned labels have exactly matched heart-rate changes", () => {
  for (const [seed,association] of [[1061,100],[2307,100],[3941,-100]]) {
    const people = cohort(seed,association);
    const hr = label => people.filter(p => p.label===label).map(p=>p.hr);
    assert.equal(hr(1).length,100);
    assert.deepEqual(hr(1),hr(-1));
  }
  assert.throws(()=>cohort(10,101));
});

test("frozen index uses training moments and no test labels", () => {
  const train = [
    {hr:12,co:0,tpr:4,motion:0},
    {hr:16,co:2,tpr:8,motion:0}
  ];
  const models = fit(train);
  const test = {hr:16,co:4,tpr:4,motion:2};
  // z(HR) = 1, z(CO) = 3, z(TPR) = -1 from training only.
  assert.deepEqual(models.map(score=>score(test)),[1,4,1.75]);
  const batch = evaluate([test,{...test,hr:200,co:-900,tpr:500}],models);
  assert.equal(batch[1].points[0].x,4);
  for (const predict of models)
    assert.equal(predict({...test,label:-1}),predict({...test,label:1}));
});

test("task reversal moves the apparent score while preserving the simulated responses", () => {
  const demo = experiment();
  assert.deepEqual(demo.familiar.map(r=>r.matches),[100,192,133]);
  assert.deepEqual(demo.transfer.map(r=>r.matches),[100,38,136]);
  assert.equal(experiment(0).transfer[1].matches,128);
  assert.equal(experiment(100).transfer[1].matches,188);
  for (let value=-100; value<=100; value+=5) {
    const {familiar,transfer} = experiment(value);
    assert.deepEqual(familiar,demo.familiar);
    assert.deepEqual(transfer[0],demo.transfer[0]);
    transfer[2].points.forEach(({x},i) =>
      assert.ok(Math.abs(x-demo.transfer[2].points[i].x)<1e-12));
    for (const row of transfer) {
      assert.equal(row.n,200);
      assert.equal(row.challenge+row.threat,row.matches);
    }
  }
});
