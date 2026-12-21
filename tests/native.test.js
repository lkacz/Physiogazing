// Independent reconstruction of the expected measurements in the synthetic
// SuperNova export. This test runs without the desktop software.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const evidence = require("../docs/native.json");

const modes = ["automatic", "pressure_only", "all_channels"];
const windows = [[0,120], [0,60], [60,120], [120,240], [120,180], [180,240]];
const close = (got, expected) => {
  assert.ok(Number.isFinite(got) && Math.abs(got-expected) < 1e-9, got+" vs "+expected);
};

function generate() {
  const rest  = [[800,820,830,780,770], [118,120,122,124,121]];
  const task  = [[660,680,680,680,660,640], [118,120,122,124,122,120]];
  const burst = [[600,580,560,555,550,570,585], [118,120,122,124,122,120,121]];
  const beats = [];
  for (let start=0; start<240000; start+=4000) {
    const fast = start>=200000 && start<224000;
    const [durations, pressure] = start<120000 ? rest : fast ? burst : task;
    let ms = start;
    for (let i=0; i<durations.length; i++) {
      const dt = durations[i];
      const sbp = pressure[i] + (fast ? 20 : 0) + (ms===145340 ? 120 : 0);
      beats.push({ms, hr:Math.round(60000/dt), sbp, fast});
      ms += dt;
    }
    assert.equal(ms,start+4000);
  }
  beats.push({ms:240000, hr:91, sbp:118, fast:false});
  return beats;
}

test("all 36 exported SuperNova summaries match the specified synthetic sequence", () => {
  assert.equal(evidence.synthetic,true);
  assert.equal(evidence.software.name,"SuperNova");
  assert.deepEqual(evidence.detector,{
    method:"mad", window_sec:20, threshold:3, interpolation:"linear",
    max_gap_sec:2, max_gap_beats:3, edits:{}
  });
  const beats = generate();
  assert.equal(beats.length,337);
  assert.equal(beats[188].sbp,242);
  // One known, isolated pressure spike. Compute the interpolated value by hand.
  const [a,x,b] = beats.slice(187,190);
  x.sbp = a.sbp + (b.sbp-a.sbp)*(x.ms-a.ms)/(b.ms-a.ms);
  assert.equal(x.sbp,122);
  assert.equal(evidence.rows.length,modes.length*windows.length*2);
  for (const scenario of modes) for (const signal of ["hr","sbp"]) {
    const removeStep = scenario==="all_channels" || (scenario==="pressure_only" && signal==="sbp");
    const usable = beat => !(removeStep && beat.fast);
    for (const [start,stop] of windows) {
      const r = evidence.rows.find(row => row.signal===signal && row.scenario===scenario &&
        row.start===start && row.stop===stop);
      assert.ok(r);
      let total=0, used=0, filled=0, sum=0, integral=0, duration=0;
      for (let i=0; i<beats.length-1; i++) {
        const here=beats[i], next=beats[i+1];
        if (here.ms<1000*start || here.ms>=1000*stop) continue;
        total++;
        if (!usable(here)) continue;
        used++;
        sum += here[signal];
        if (signal==="sbp" && i===188) filled++;
        // Every bin boundary is a beat in this example. Integrate in ms.
        assert.ok(next.ms <= stop*1000);
        if (!usable(next)) continue;
        duration += next.ms-here.ms;
        integral += (here[signal]+next[signal])*(next.ms-here.ms)/2;
      }
      assert.equal(r.total,total);
      assert.equal(r.used,used);
      assert.equal(r.excluded,total-used);
      assert.equal(r.filled,filled);
      assert.equal(r.flagged,signal==="sbp" && !removeStep && start<=200 && stop>200);
      close(r.mean,sum/used);
      close(r.weighted,integral/duration);
      close(r.covered,duration/1000);
    }
  }
});

test("global rejection discards a real planted HR response in the task", () => {
  const task = evidence.rows.filter(row => row.start===120 && row.stop===240);
  function means(signal) {
    return modes.map(scenario => task.find(r => r.scenario===scenario && r.signal===signal).mean);
  }
  const [automatic, selective, blanket] = means("hr");
  close(automatic,(144*90+42*105)/186);
  close(selective,automatic);
  close(blanket,90);
  const [unreviewed, reviewed, global] = means("sbp");
  close(unreviewed,121+20*42/186);
  close(reviewed,121);
  close(global,reviewed);
});
