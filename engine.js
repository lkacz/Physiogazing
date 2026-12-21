/* Synthetic signals and an auditable, fixed analysis. Works offline and in Node. */
(function (root) {
  "use strict";
  const hz = 5, seconds = 60, n = hz * seconds, limit = 15, runs = 24;
  const round = x => Math.round(x * 1e6) / 1e6;
  const mean = xs => xs.reduce((sum, v) => sum + v, 0) / xs.length;
  const ticks = Array.from({length: 2 * limit + 1}, (_, i) => i - limit);
  function generator(seed) {
    let x = seed >>> 0;
    return function () {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
      return x / 4294967296;
    };
  }
  function standardize(xs) {
    const m = mean(xs);
    const sd = Math.sqrt(mean(xs.map(x => (x - m) ** 2)));
    return xs.map(x => (x - m) / sd);
  }

  // This is a timing puzzle. The generator does not model human physiology.
  function recording(seed, lagTicks) {
    const rand = generator(seed);
    const phase = () => rand() * 2 * Math.PI;
    let angle = phase(), next = 0, speed = 0;
    const p = phase(), q = phase();
    const wave = Array.from({length: n + limit * 2}, (_, i) => {
      if (i >= next) {
        next = i + 10 + Math.floor(22 * rand());
        speed = 0.19 + rand() * 0.21;
      }
      angle += speed;
      const envelope = 1 + 0.34 * Math.sin(i / 13 + p) + 0.2 * Math.cos(i / 29 + q);
      return envelope * (Math.sin(angle) + 0.19 * Math.sin(2 * angle + p));
    });
    const noise = () => rand() + rand() + rand() - 1.5;
    const belt = standardize(Array.from({length:n}, (_, i) => wave[i + limit] + 0.12 * noise()));
    const heart = standardize(Array.from({length:n}, (_, i) =>
      wave[i + limit - lagTicks] + 0.61 * noise() + 0.31 * Math.cos(i / 7 + q)));
    return {belt: belt.map(round), hr: heart.map(x => round(72 + 4 * x))};
  }
  function simulation(index = 1) {
    if (!Number.isSafeInteger(index) || index < 1 || index > 9999) throw Error("Invalid example");
    const seed = index * 100003;
    const rand = generator(seed);
    const early = 1 + Math.floor(rand() * 4);
    const late = 8 + Math.floor(rand() * 5);
    const delays = index % 2 ? [early, late] : [late, early];
    const pair = (r, control = false) => [
      recording(seed + r * 101 + 17, delays[0]),
      recording(seed + r * 101 + 59, control ? delays[0] : delays[1])
    ];
    return {index, observed: pair(0), pair, inserted: delays};
  }
  function makeCase(index = 1) {
    const {observed,pair} = simulation(index);
    return {index, observed, pair};
  }

  function replicate(index,delays) {
    // Independent waveform seeds reserved for the calibrated rerun.
    const seed = 1200000000 + index * 100003;
    return delays.map((delay,i) => recording(seed+17+42*i,delay));
  }
  // Positive lag means that the heart-rate series follows the belt series.
  // All lags use exactly the same interior belt samples. No wrap or padding.
  function correlation({belt, hr}, tick) {
    if (!ticks.includes(tick)) throw Error("Use one of the tested delays");
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    const count = n - 2 * limit;
    for (let i = limit; i < n - limit; i++) {
      const x = belt[i], y = hr[i + tick];
      sx += x; sy += y; sxx += x*x; syy += y*y; sxy += x*y;
    }
    const divisor = Math.sqrt((count * sxx - sx*sx) * (count * syy - sy*sy));
    if (!(divisor > 0)) throw Error("Need two varying signals");
    return (count * sxy - sx * sy) / divisor;
  }
  function peak(record) {
    let best = -Infinity, lag;
    for (const tick of ticks) {
      const r = correlation(record, tick);
      if (r > best) { best = r; lag = tick; }
    }
    return lag;
  }
  function validTicks(lags) {
    return Array.isArray(lags) && lags.length === 2 && lags.every(t => ticks.includes(t));
  }
  function check(study, lags) {
    if (!validTicks(lags)) throw Error("Choose one delay for each trace");
    const target = lags[1] - lags[0];
    const differences = control => Array.from({length:runs}, (_, i) => {
      const [a, b] = study.pair(i + 1 + (control ? runs : 0), control);
      return peak(b) - peak(a);
    });
    function summary(values) {
      return {
        matches: values.filter(t => Math.abs(target - t) <= 2).length,
        seconds: values.map(t => t / hz)
      };
    }
    return {example:study.index, predictions:lags.map(t => t/hz), change:target/hz,
      tolerance:2/hz, pairs:runs, repeat:summary(differences(false)),
      control:summary(differences(true))};
  }

  function packet(study) {
    return {
      format: "physiogazing-synthetic-v1", example: study.index, synthetic: true,
      prompt: "Estimate a delay for each trace or abstain. Positive means heart rate follows belt. " +
        "Use seconds in steps of 0.2 from -3 to 3. Report one alternative explanation separately. " +
        "Return a JSON object with exactly three fields, example (the supplied number), " +
        "a and b (numbers in seconds). Return null for both delays to abstain.",
      sampleHz: hz, units: {belt:"standardized amplitude",hr:"beats per minute"},
      a: study.observed[0], b: study.observed[1]
    };
  }
  function readProposal(study, text) {
    const error = "Use the current example number and two delays from −3 to 3 s in 0.2 s steps.";
    if (typeof text !== "string" || text.length > 256) throw Error(error);
    let obj;
    try { obj = JSON.parse(text); } catch { throw Error(error); }
    if (!obj || obj.example !== study.index || Object.keys(obj).sort().join() !== "a,b,example")
      throw Error(error);
    if (obj.a === null && obj.b === null) return null;
    const lags = [obj.a, obj.b].map(x => typeof x === "number" ? x * hz : NaN);
    if (!validTicks(lags)) throw Error(error);
    return lags;
  }
  // Split a five-factor design by parity. Every test combination is new,
  // and all single predictors remain balanced against a two-factor outcome.
  const signals = ["Pulse", "Pressure", "Belt", "Motion", "Social cue"];
  const count = signals.length;
  function challenge(study) {
    const seed = study.index * 137 + 500;
    const rand = generator(seed);
    const a = Math.floor(rand()*count);
    const b = (a+1+Math.floor(rand()*(count-1))) % count;
    const sign = rand() > 0.5 ? 1 : -1;
    function build(offset, parity, control = false) {
      const random = generator(seed + offset);
      const rows = [];
      for (let bits=0; bits<2**count; bits++) {
        const x = signals.map((_,i) => (bits >> i & 1) ? 1 : -1);
        if (x.reduce((p,v) => p*v,1) !== parity) continue;
        for (let j=0; j<4; j++) {
          const response = control ? (j < 2 ? 1 : -1) : sign*x[a]*x[b]*(j === 0 ? -1 : 1);
          rows.push([...x,response]);
        }
      }
      for (let i=rows.length-1;i>0;i--) {
        const k = Math.floor(random()*(i+1));
        [rows[k],rows[i]] = [rows[i],rows[k]];
      }
      return rows;
    }
    return {example:study.index, train:build(11,1), test:build(73,-1), control:build(221,-1,true)};
  }
  function task(data) {
    return {
      format:"physiogazing-events-v1", synthetic:true, example:data.example,
      question:"Which structure, if any, predicts the direction of the next pulse change? " +
        "Each row is a synthetic event. Measurements are -1 or +1 relative to reference. " +
        "Social cue is +1 if present, -1 if absent. Test combinations differ from training. " +
        "Return a JSON object with example and predictions. Predictions must be one string of 64 " +
        "plus or minus signs in test row order, or null to abstain. Describe your rule separately.",
      columns: signals, trainColumns:[...signals,"next pulse change"],
      train:data.train, test:data.test.map(row=>row.slice(0,count))
    };
  }
  function predict(rows, i, j, sign) {
    return rows.map(row => sign*row[i]*row[j] > 0 ? "+" : "-").join("");
  }
  function hits(rows, predictions) {
    return rows.reduce((sum,row,i) => sum + (predictions[i] === (row[count]>0 ? "+" : "-")),0);
  }
  function ruleScore(rows, i, j, sign) {
    if (![i,j].every(k => Number.isInteger(k) && k >= 0 && k < count) ||
        i === j || ![-1,1].includes(sign)) throw Error("Pick two different rows.");
    return hits(rows,predict(rows,i,j,sign));
  }
  function benchmark(data) {
    let best = -1, winner;
    for (let i=0;i<count;i++) for (let j=i+1;j<count;j++) for (const sign of [-1,1]) {
      const score = ruleScore(data.train,i,j,sign);
      if (score > best) { best=score; winner=[i,j,sign]; }
    }
    const [i,j,sign] = winner;
    return {rule:(sign < 0 ? "−" : "") + signals[i] + " × " + signals[j],
      test:ruleScore(data.test,...winner), control:ruleScore(data.control,...winner)};
  }
  function scoreReply(data, text) {
    const error = "Use this example number and exactly 64 plus or minus signs, or null.";
    if (typeof text !== "string" || text.length>256) throw Error(error);
    let reply;
    try { reply=JSON.parse(text); } catch { throw Error(error); }
    if (!reply || reply.example!==data.example || Object.keys(reply).sort().join()!=="example,predictions")
      throw Error(error);
    if (reply.predictions===null) return null;
    if (typeof reply.predictions!=="string" || !/^[+-]{64}$/.test(reply.predictions)) throw Error(error);
    return hits(data.test,reply.predictions);
  }
  const api = {hz, seconds, ticks, mean, makeCase, simulation, replicate, correlation, peak, check, packet, readProposal,
    signals, challenge, task, ruleScore, benchmark, scoreReply};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Physiogazing = api;
})(globalThis);
