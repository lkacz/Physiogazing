/* Offline instrument checks for the matched-recordings exercise. */
(function (root) {
  "use strict";
  const E = typeof module === "object" ? require("./engine.js") : root.Physiogazing;
  const labels = Object.freeze({
    response: "Response only", artifact: "Recording only", mixed: "Both changed", unresolved: "Unresolved"
  });
  const tools = Object.freeze({
    clock: "Compare shared pulses on both acquisition clocks before processing.",
    replay: "Replay simultaneous inputs through the processing paths with clocks bypassed.",
    repeat: "Repeat both blocks with the same clocks and processing."
  });
  const worlds = ["clock", "response", "processing", "mixed", "missing", "unstable"];
  const round = x => Math.round(x*1000)/1000;
  const spread = ticks => ticks/E.hz;
  function lags(records) {
    const [a,b] = records.map(E.peak);
    return {a:spread(a), b:spread(b), change:spread(b-a)};
  }

  // A positive number means the heart-rate channel arrives later than the belt.
  // The fifth offset is deliberately discordant. Its position changes with the case.
  function measurements(delta, seed) {
    const a = [], b = [];
    const errors = [0,-0.021,0.008,0.026,0.47];
    for (let k=0;k<5;k++) {
      const t = round(0.06+0.013*Math.sin(k+seed));
      a.push(t);
      b.push(round(t+delta+errors[(k+seed)%5]));
    }
    return {a,b};
  }
  function evaluate(pulses) {
    if (!pulses || ![pulses.a,pulses.b].every(xs=>Array.isArray(xs) &&
      xs.length===5 && Array.from(xs).every(Number.isFinite))) return null;
    const offsets = pulses.b.map((x,i) => round(x-pulses.a[i])).sort((x,y)=>x-y);
    if (!offsets.every(Number.isFinite)) return null;
    const median = offsets[2];
    if (offsets.filter(x => Math.abs(round(x-median))<=0.06).length<4) return null;
    return round(Math.round(median*E.hz)/E.hz);
  }
  function build(index,world) {
    if (!worlds.includes(world)) throw Error("Unknown simulation");
    const study = E.simulation(index);
    const [a,b] = study.inserted, delta = b-a;
    let clock = 0, replay = 0;
    if (world==="clock") clock = delta;
    if (world==="processing" || world==="missing") replay = delta;
    if (world==="mixed") clock = Math.trunc(delta/2);
    const response = delta-clock-replay;
    const evidence = {
      clock:measurements(spread(clock),index),
      replay:measurements(spread(replay),index+2),
      repeat:lags(study.pair(75))
    };
    if (world==="missing") evidence.replay = null;
    if (world==="unstable") {
      const pulses = evidence.clock;
      pulses.b = pulses.a.map((v,k) => round(v+[-0.48,-0.25,0,0.22,0.46][k]));
    }
    const target = ["missing","unstable"].includes(world) ? "unresolved" :
      response===0 ? "artifact" : response===delta ? "response" : "mixed";
    const rerun = E.replicate(index,[a,a+response]);
    return {observed:study.observed, estimate:lags(study.observed), evidence, target,
      replication:lags(rerun), response:spread(response), world};
  }
  function diagnose(estimate, evidence) {
    const clock = evaluate(evidence.clock), replay = evaluate(evidence.replay);
    if (clock===null || replay===null)
      return {clock,replay,residual:null,decision:"unresolved"};
    const bias = round(clock+replay), residual = round(estimate.change-bias);
    const small = n => Math.abs(n)<=0.2;
    const decision = small(residual) && small(bias) ? "unresolved" :
      small(residual) ? "artifact" : small(bias) ? "response" : "mixed";
    return {clock,replay,residual,decision};
  }
  function packet(run, id, checks) {
    if (!Array.isArray(checks) || checks.length>2 || new Set(checks).size!==checks.length)
      throw Error("Use up to two different checks");
    const results = {};
    for (const name of checks) {
      if (typeof name!=="string" || !Object.hasOwn(tools,name)) throw Error("Unknown check");
      results[name] = run.evidence[name];
    }
    return {
      format:"physiogazing-evidence-v1", synthetic:true, id,
      task:"Determine why heart-rate delay relative to belt changed from A to B. " +
        "The measured change is response change plus clock change plus processing change. " +
        "Predict the change remaining on a new calibrated system in seconds from -6 to 6 in 0.2 s steps. " +
        "A known shift can be response only, recording only, or both. " +
        "Use unresolved if the evidence cannot identify the components. No hidden compensating shifts. " +
        "Choose up to two different checks, one per turn. A supported attribution requires evidence " +
        "for both recording paths. Then return a decision. " +
        "Explain the alternative you ruled out separately.",
      units:"5 Hz. Belt in SD, hr in bpm. Timing in seconds. Positive means later hr. " +
        "Each clock or replay check returns five paired delays for A and B. " +
        "Use the median B minus A rounded to 0.2 s if four differences are within 0.06 s of the median. " +
        "Missing or unstable calibration is inconclusive. Treat differences up to 0.2 s as negligible.",
      observations:run.observed, estimatedDelays:run.estimate, tools, results,
      remaining:2-checks.length,
      reply:{id,check:"clock | replay | repeat"},
      final:{id,decision:"response | artifact | mixed | unresolved",prediction:"seconds or null for unresolved"}
    };
  }
  function parse(text,id,checks) {
    const err = "Use the current ID and one unused check, or a decision with a prediction in seconds.";
    if (typeof text!=="string" || text.length>350) throw Error(err);
    let obj;
    try { obj=JSON.parse(text); } catch { throw Error(err); }
    if (!obj || obj.id!==id) throw Error(err);
    const keys = Object.keys(obj).sort().join();
    if (keys==="check,id" && typeof obj.check==="string" && Object.hasOwn(tools,obj.check)
        && checks.length<2 && !checks.includes(obj.check)) return obj;
    if (keys==="decision,id,prediction" && typeof obj.decision==="string" &&
        Object.hasOwn(labels,obj.decision) && (obj.decision==="unresolved" ? obj.prediction===null :
          Number.isFinite(obj.prediction) && Math.abs(obj.prediction)<=6 &&
          Number.isInteger(obj.prediction*E.hz))) return obj;
    throw Error(err);
  }
  function grade(run,checks,decision,prediction) {
    const complete = ["clock","replay"].every(key=>checks.includes(key));
    const identified = run.target!=="unresolved";
    const supported = decision===run.target && (!identified || complete);
    const forecast = !identified || prediction===null ? null : Math.abs(round(prediction-run.replication.change))<=0.2;
    return {supported, forecast, correct:supported && (identified ? forecast===true : prediction===null)};
  }
  const api = {labels, tools, worlds, evaluate, build, diagnose, packet, parse, grade, round};
  if (typeof module === "object") module.exports=api;
  else root.Evidence=api;
})(globalThis);
