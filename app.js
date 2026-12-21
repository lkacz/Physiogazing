"use strict";

const E = Physiogazing;
const el = id => document.getElementById(id);
const names = ["A", "B"];
let study = E.makeCase(), lags = [0,0], shown = 0, timer, report;
let method = "manual", events;
const signed = x => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(1) + " s";

const loops = [
  ["Explain", "Describe the lag calculation and its limits. A reviewer should be able to reproduce it from the definition."],
  ["Observe", "Inspect two time series, their units and their sampling rate. Withhold the generator settings and check pairs."],
  ["Act", "Propose two delays. The reviewer can apply these values to the chart, change them or decline."],
  ["Iterate", "Use the fit on the observed pair to revise a prediction. Reserve unseen pairs for a final check."],
  ["Evolve", "Collect failure cases and propose a change to the analysis instructions. Retest it before adoption."],
  ["Federate", "Share a reviewed test specification with a second team. Ask them to run it independently on their own system."]
];
loops.forEach(([title, detail], i) => {
  const block = document.createElement("article");
  block.className = "card";
  block.innerHTML = '<h2><span>0' + (i+1) + '</span>' + title + '</h2><p>' + detail + '</p>';
  el("verbs").append(block);
});

function pause() {
  clearInterval(timer);
  timer = undefined;
  el("play").textContent = "▶";
  el("play").setAttribute("aria-label","Play cursor");
}
function navigate() {
  const id = ["investigate","appraisal","desktop","transfer","lab","loops","research","discovery"].find(x => "#" + x === location.hash) || "lab";
  pause();
  document.querySelectorAll("main > section").forEach(s => s.hidden = s.id !== id);
  document.querySelectorAll("nav a").forEach(a => {
    if (a.hash === "#" + (id==="discovery" ? "lab" : id)) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  window.scrollTo(0,0);
  if (id === "lab") draw();
}
function point(svg, values, shift, center, range, color) {
  const w = svg.clientWidth, h = svg.clientHeight;
  if (!w || !h) return;
  const x = i => w * i / values.length;
  const y = v => h/2 - (v-center) * h / range;
  let markup = "";
  for (let k=0;k<=6;k++)
    markup += '<line class="grid" x1="'+w*k/6+'" x2="'+w*k/6+'" y1="0" y2="'+h+'"/>';
  for (let k=0;k<=4;k++)
    markup += '<line class="grid" x1="0" x2="'+w+'" y1="'+h*k/4+'" y2="'+h*k/4+'"/>';
  const positions = values.map((v,i) => x(i-shift).toFixed(2)+","+y(v).toFixed(2)).join(" ");
  svg.innerHTML = markup + '<polyline class="wave" stroke="'+color+'" points="'+positions+'"/>' +
    '<line class="cursor" y1="0" y2="'+h+'"/><circle r="4.5" stroke="'+color+'" stroke-width="2.5" fill="#101f35"/>';
  svg.moveCursor = t => {
    const line = svg.querySelector(".cursor"), dot = svg.querySelector("circle");
    line.setAttribute("x1",x(t));
    line.setAttribute("x2",x(t));
    const value = values[t + shift];
    dot.setAttribute("cx",x(t));
    dot.setAttribute("cy",value === undefined ? -15 : y(value));
  };
}
function inspect() {
  const t = Number(el("time").value), rec = study.observed[shown];
  const hr = rec.hr[t+lags[shown]];
  el("clock").textContent = (t / E.hz).toFixed(1) + " s";
  el("time").setAttribute("aria-valuetext",el("clock").textContent);
  el("belt").textContent = rec.belt[t].toFixed(2) + " SD";
  el("rate").textContent = hr === undefined ? "—" : hr.toFixed(1) + " bpm";
  for (const id of ["breath","heart"]) el(id).moveCursor?.(t);
}
function draw() {
  const rec = study.observed[shown], lag = lags[shown];
  for (const i of [0,1]) {
    el("tab"+i).setAttribute("aria-pressed",String(i === shown));
    el("adjust"+i).toggleAttribute("aria-current",i === shown);
    el("lag"+i).value = lags[i];
    el("val"+i).textContent = signed(lags[i]/E.hz);
    el("lag"+i).setAttribute("aria-valuetext",signed(lags[i]/E.hz));
  }
  el("rlabel").textContent = "Correlation · " + names[shown];
  el("correlation").textContent = E.correlation(rec,lag).toFixed(3);
  el("change").textContent = signed((lags[1]-lags[0])/E.hz);
  el("shift").textContent = lag ? "delay "+signed(lag/E.hz) : "original";
  point(el("breath"),rec.belt,0,0,7,"#51e2c6");
  point(el("heart"),rec.hr,lag,72,28,"#ffb574");
  inspect();
}
function choose(next, source) {
  method = source;
  lags = next;
  el("sampleProposal").hidden = study.index !== 1;
  el("sampleApply").textContent = source === "scripted example" ? "Undo suggestion" : "Try suggestion";
  el("sampleStatus").firstChild.textContent = source === "scripted example"
    ? "Scripted example applied · No AI ran. " : "Scripted example · No AI runs here. ";
  report = null;
  el("result").hidden = true;
  draw();
}
function ruleInputs() {
  return ["left","right","direction"].map(id => Number(el(id).value));
}
function trainRule() {
  const inputs = ruleInputs();
  el("ruleScore").textContent = "";
  el("ruleTest").disabled = inputs[0] === inputs[1];
  el("training").textContent = el("ruleTest").disabled ? "Pick two different rows." :
    E.ruleScore(events.train,...inputs) + " of 64 training events correct";
}
for (const id of ["left","right","direction"]) el(id).onchange = trainRule;
el("ruleTest").onclick = () => {
  const inputs = ruleInputs();
  el("ruleScore").textContent = E.ruleScore(events.test,...inputs)+" of 64 new events correct. "+
    E.ruleScore(events.control,...inputs)+" of 64 controls correct. Repeated checks reuse these events.";
};
function init() {
  events = E.challenge(study);
  el("tryRule").open = false;
  for (const id of ["left","right"])
    el(id).replaceChildren(...E.signals.map((name,i) => new Option(name,String(i))));
  el("right").value = "1";
  el("direction").value = "1";
  trainRule();
  el("answer").value = "";
  el("gradeText").textContent = "";
  el("solution").hidden = true;
  el("eventId").textContent = "Example " + study.index;
  el("eventFormat").textContent = 'Example of an abstention  {"example":' + study.index + ',"predictions":null}';
  el("matrix").replaceChildren();
  [...E.signals,"Next pulse"].forEach((name,k) => {
    const line = document.createElement("div");
    line.className = "stripe";
    line.innerHTML = "<span>"+name+"</span>"+events.train.map((event,j) =>
      '<b class="'+(event[k]>0 ? "high" : "low")+'" title="Event '+(j+1)+' · '+name+' '+(event[k]>0?"+1":"−1")+'"></b>').join("");
    el("matrix").append(line);
  });
  el("pair").textContent = "Pair " + String(study.index).padStart(2,"0");
  el("packetId").textContent = el("pair").textContent;
  el("format").textContent = 'Format example  {"example":' + study.index + ',"a":0,"b":0}';
  el("reply").value = "";
  el("response").textContent = "";
  shown = 0;
  pause();
  el("time").value = 117;
  choose([0,0],"manual");
}
function save(data, kind) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  a.download = "physiogazing-"+kind+"-"+study.index+".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
}
function testPrediction() {
  pause();
  report = {synthetic:true, method, ...E.check(study,lags)};
  const box = el("result");
  box.hidden = false;
  el("prediction").textContent = "Your prediction is " + signed(report.change) +
    " for B − A. Each colored mark is a pair whose correlation scan came within " +
    report.tolerance + " s of that change.";
  el("scores").replaceChildren();
  for (const [label, group] of [["Same timing pattern",report.repeat],["No-change control",report.control]]) {
    const row = document.createElement("div");
    row.className = "score";
    const marks = group.seconds.map(value => '<span class="' +
      (Math.abs(value-report.change) <= report.tolerance+1e-8 ? "hit" : "") + '"></span>').join("");
    row.innerHTML = '<span>'+label+'</span><div class="marks" aria-hidden="true">'+marks+
      '</div><strong>'+group.matches+' / '+report.pairs+'</strong>';
    el("scores").append(row);
  }
  const msg = report.repeat.matches > report.control.matches
    ? "The prediction matches the repeated pattern more often. A sensor delay could produce the same result."
    : report.control.matches > report.repeat.matches
      ? "The prediction fits the no-change controls better. Try the correlation estimate."
      : "This prediction does not distinguish the two groups. Check the direction and size of the delay.";
  el("interpretation").textContent = msg + " These counts score only the change in delay. Reusing the same pairs makes later tests exploratory.";
  box.focus({preventScroll:true});
  box.scrollIntoView({block:"nearest"});
}
for (const i of [0,1]) {
  el("tab"+i).onclick = () => { shown = i; draw(); };
  el("lag"+i).oninput = e => {
    shown = i;
    const updated = [...lags];
    updated[i] = Number(e.target.value);
    choose(updated,"manual");
  };
}
for (const id of ["breath","heart"]) {
  const svg = el(id);
  const scrub = e => {
    pause();
    const box = svg.getBoundingClientRect();
    el("time").value = Math.round((e.clientX-box.left)/box.width*E.hz*E.seconds);
    inspect();
  };
  svg.onpointerdown = e => { svg.setPointerCapture(e.pointerId); scrub(e); };
  svg.onpointermove = e => { if (svg.hasPointerCapture(e.pointerId)) scrub(e); };
}
el("time").oninput = () => { pause(); inspect(); };
el("play").onclick = () => {
  if (timer) { pause(); return; }
  el("play").textContent = "Ⅱ";
  el("play").setAttribute("aria-label","Pause cursor");
  timer = setInterval(() => {
    el("time").value = (Number(el("time").value)+1) % (E.seconds*E.hz);
    inspect();
  },1000/E.hz);
};
el("fit").onclick = () => choose(study.observed.map(E.peak),"correlation");
let beforeExample;
el("sampleApply").onclick = () => {
  if (study.index !== 1) return;
  pause();
  if (method === "scripted example") {
    choose(beforeExample.lags, beforeExample.method);
  } else {
    beforeExample = {lags: [...lags], method};
    const example = E.readProposal(study, '{"example":1,"a":0.8,"b":2.4}');
    choose(example, "scripted example");
  }
};
el("reset").onclick = () => choose([0,0],"manual");
el("next").onclick = () => { study = E.makeCase(study.index % 9999 + 1); init(); };
el("test").onclick = testPrediction;
el("export").onclick = () => { if (report) save(report,"check"); };
el("packet").onclick = () => save(E.packet(study),"challenge");
el("task").onclick = () => save(E.task(events),"events");
el("grade").onclick = () => {
  try {
    const score = E.scoreReply(events,el("answer").value);
    el("gradeText").textContent = score === null ? "Abstention received." : score+" of 64 test responses correct.";
  } catch(e) { el("gradeText").textContent = e.message; }
};
el("reveal").onclick = () => {
  const result = E.benchmark(events);
  el("rule").textContent = "Predict the sign of " + result.rule;
  el("performance").textContent = "This rule predicts "+result.test+" of 64 test events and "+
    result.control+" of 64 control events. The controls have no input–outcome relationship.";
  el("solution").hidden = false;
};
el("apply").onclick = () => {
  try {
    const proposal = E.readProposal(study,el("reply").value);
    if (!proposal) {
      el("response").textContent = "Abstention received. Your sliders have stayed in place.";
      return;
    }
    el("response").textContent = "Proposal loaded. You can revise it or reset both delays.";
    choose(proposal,"external proposal");
    location.hash = "lab";
  } catch (e) { el("response").textContent = e.message; }
};
window.addEventListener("hashchange",navigate);
new ResizeObserver(draw).observe(el("breath"));
init();
navigate();

// Keep trial state local. Only a locked rule can request test-lab outcomes.
function setupTransfer(T) {
  const labs = ["A","B","C"];
  const labels = {offset:"Sensor offset", response:"Real rise", unresolved:"Unresolved"};
  let rule = {mode:"level", tolerance:1}, trial = 0, locked = false;
  let results, lab = "A", index = 0;
  const cases = Array.from({length:16}, (_, i) => {
    const button = document.createElement("button");
    button.addEventListener("click", () => inspectCase(lab,i));
    el("trCases").append(button);
    return button;
  });
  const delta = value => (value > 0 ? "+" : "") + value;

  function plot(row) {
    const svg = el("trPlot");
    const complete = row.before !== null && row.during !== null;
    const change = complete ? delta(row.during-row.before) : "Missing";
    el("trChange").textContent = row.reliable ? change : "Flagged";
    svg.setAttribute("aria-label", "Pressure means in mmHg before and during the event. Primary 121 and 141. Second " +
      (row.before ?? "missing") + " and " + (row.during ?? "missing") + (row.reliable ? "." : ", unreliable."));
    const y = v => 154 - (v-95)*1.8;
    let markup = "";
    for (const tick of [100,120,140,160]) {
      markup += `<line x1="20%" x2="80%" y1="${y(tick)}" y2="${y(tick)}" class="trGrid"/>
        <text class="trTick" x="0" y="${y(tick)+4}">${tick}</text>`;
    }
    if (complete) markup += `<line class="trSecondary" x1="20%" x2="80%" y1="${y(row.before)}" y2="${y(row.during)}"/>`;
    markup += `<line class="trPrimary" x1="20%" x2="80%" y1="${y(121)}" y2="${y(141)}"/>`;
    for (const [x,primary,second,caption] of [[20,121,row.before,"176–200 s"],[80,141,row.during,"200–224 s"]]) {
      const left = x === 20, anchor = left ? "end" : "start";
      const textX = x + (left ? -3 : 3);
      // Separate labels for near-identical readings without moving the data points.
      const spread = second === null ? 0 : Math.max(0, (20 - Math.abs(y(primary)-y(second))) / 2);
      const shift = primary >= second ? -spread : spread;
      if (second !== null) markup += `<circle class="trSecondMark" cx="${x}%" cy="${y(second)}" r="7"/>`;
      markup += `<circle class="trFirstMark" cx="${x}%" cy="${y(primary)}" r="4"/>
        <text class="trFirstMark" x="${textX}%" text-anchor="${anchor}" y="${y(primary)+shift+5}">${primary}</text>
        <text class="trSecondMark" x="${textX}%" text-anchor="${anchor}" y="${second === null ? 34 : y(second)-shift+5}">${second ?? "—"}</text>
        <text x="${x}%" y="179" text-anchor="middle">${caption}</text>`;
    }
    svg.innerHTML = markup;
  }

  function inspectCase(nextLab, nextIndex, jump = false) {
    if (!results[nextLab]) return;
    lab = nextLab;
    index = nextIndex;
    const {rows} = results[lab], row = rows[index];
    el("trCode").textContent = "Case " + row.code;
    for (const name of labs) {
      el("tr"+name).disabled = !results[name];
      el("tr"+name).setAttribute("aria-pressed", String(lab === name));
    }
    cases.forEach((button,i) => {
      const hit = rows[i].prediction === rows[i].expected;
      button.textContent = rows[i].code.slice(1) + (hit ? " ✓" : " ×");
      button.classList.toggle("trMiss", !hit);
      button.setAttribute("aria-label", "Case " + rows[i].code + (hit ? ", correct" : ", incorrect"));
      button.setAttribute("aria-pressed", String(index === i));
    });
    plot(row);
    el("trPrediction").textContent = "Rule · " + labels[row.prediction];
    el("trTruth").textContent = "Answer · " + labels[row.expected];
    const twin = {C02:"C14", C14:"C02", C08:"C13", C13:"C08"}[row.code];
    let text;
    if (!row.reliable) text = "The second sensor failed its reliability check. Defer this decision.";
    else if (row.before === null) text = "The second sensor has no earlier reading. Both rules require a complete pair.";
    else if (twin) {
      const truth = row.expected === "unresolved" ? "A 10 mmHg rise and a 10 mmHg offset coexist." :
        row.expected === "response" ? "All 20 mmHg come from a genuine rise." : "All 20 mmHg come from a sensor offset.";
      text = truth + " " + twin + " has identical readings but a different cause.";
    }
    else if (row.code === "B02") text = "The second sensor starts 18 mmHg lower. Its final reading of 122 suggests an offset, yet its 19 mmHg rise supports a genuine response.";
    else {
      const level = rule.mode === "level";
      text = (level ? "Second level " + row.during : "Second change " + delta(row.during-row.before)) +
        " mmHg. " + (row.prediction === "unresolved" ? "Neither target is within tolerance." :
          "Within tolerance of " + (row.prediction === "offset" ? (level ? 121 : 0) : (level ? 141 : 20)) + " mmHg.");
    }
    el("trExplanation").textContent = text;
    if (jump) el("trCode").focus();
  }

  function update(status) {
    const level = rule.mode === "level";
    el("trHeading").textContent = locked ? "Locked rule" : "Build a rule on Lab A";
    for (const id of ["trLevel","trDelta","trTolerance","trFit"]) el(id).disabled = locked;
    el("trLevel").setAttribute("aria-pressed", String(level));
    el("trDelta").setAttribute("aria-pressed", String(!level));
    el("trTolerance").value = rule.tolerance;
    el("trMargin").textContent = "±" + rule.tolerance + " mmHg";
    el("trRule").textContent = level ?
      "Compare the second sensor’s final level with 121 for an offset or 141 for a real rise." :
      "Compare the second sensor’s change with 0 for an offset or +20 for a real rise.";
    results = {A:T.compare("A", rule)};
    el("trScore").textContent = results.A.correct + " / 16";
    el("trReport").hidden = !locked;
    el("trResults").replaceChildren();
    el("trFit").hidden = locked;
    el("trLock").textContent = locked ? "Revise on Lab A" : "Lock & test on B and C →";
    if (locked) {
      trial++;
      el("trTrial").textContent = "Trial " + trial;
      for (const name of labs) {
        const score = results[name] ??= T.compare(name,rule);
        const baseline = score.rows.filter(r => r.baseline === r.expected).length;
        const block = document.createElement("article");
        block.innerHTML = `<h3>Lab ${name} <small>${name === "A" ? "Training" : "Test"}</small></h3>
          <div class="row"><strong>${score.correct} / 16</strong><span>Fixed ${baseline} / 16</span></div>
          <dl>${[["False exclusions",score.falseExclusions],["Missed offsets",score.missedOffsets],
            ["Unsupported calls",score.unsupported],["Deferrals",score.deferred]].map(([k,v]) =>
            `<div class="row"><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
        el("trResults").append(block);
      }
      status = "Correct out of 16 · B " + results.B.correct + " · C " + results.C.correct +
        ". Inspect B02 and compare C02 with C14." + (trial > 1 ? " These are repeat tests." : "");
    }
    el("trStatus").textContent = status;
    inspectCase(locked ? "B" : "A", locked ? 1 : index);
  }
  const hint = "Both test labs stay hidden until you lock the rule.";
  for (const name of labs) el("tr"+name).addEventListener("click", () => inspectCase(name,name === "A" ? 0 : 1));
  for (const [id,mode] of [["trLevel","level"],["trDelta","change"]]) {
    el(id).addEventListener("click", () => { rule.mode = mode; update(hint); });
  }
  el("trTolerance").addEventListener("input", e => { rule.tolerance = +e.target.value; update(hint); });
  el("trFit").addEventListener("click", () => { rule = {...T.fit()}; update("Both methods fit A perfectly at ±2 mmHg. The tie break selects levels. Lock to test this choice."); });
  el("trLock").addEventListener("click", () => {
    locked = !locked;
    index = 0;
    update("Revise and lock again. Later trials reuse the same test cases.");
  });
  el("trFailure").addEventListener("click", () => inspectCase("B",1,true));
  el("trTwin1").addEventListener("click", () => inspectCase("C",1,true));
  el("trTwin2").addEventListener("click", () => inspectCase("C",13,true));
  update(hint);
}
setupTransfer(window.PressureTransfer);
