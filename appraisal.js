/* A synthetic transfer experiment. No empirical participants or fitted human effects. */
(function () {
  "use strict";

  function cohort(seed, alignment) {
    if (!Number.isInteger(alignment) || Math.abs(alignment) > 100)
      throw Error("Choose a movement association from −100 to +100.");
    let state = seed;
    function random() {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296;
    }
    const noise = () => random() + random() + random() + random() - 2;
    const people = [];
    for (let pair = 0; pair < 100; pair++) {
      // Only the HR increment is shared by the two members of a matched pair.
      const hr = 18 + Math.round(6 * noise());
      for (const label of [-1, 1]) {
        const motion = label * alignment / 100 + 0.6 * noise();
        const co = 0.25 * label + 1.3 * noise() + 0.75 * motion;
        const tpr = -0.25 * label + 1.3 * noise() - 0.75 * motion;
        people.push({ label, hr, co, tpr, motion });
      }
    }
    return people;
  }

  const mean = values => values.reduce((a,b) => a+b, 0) / values.length;
  function standardizer(train, feature) {
    const values = train.map(feature);
    const center = mean(values);
    const sd = Math.sqrt(mean(values.map(x => (x-center)**2)));
    return row => (feature(row)-center)/sd;
  }
  function fit(train) {
    const index = gain => {
      const co = standardizer(train, r => r.co - gain * r.motion);
      const tpr = standardizer(train, r => r.tpr + gain * r.motion);
      return r => co(r)-tpr(r);
    };
    // Frozen sign rule. The ideal correction uses the simulator's known gain.
    return [standardizer(train, r => r.hr), index(0), index(0.75)];
  }
  function evaluate(test, models) {
    return models.map(score => {
      const points = test.map(person => ({ label:person.label, x:score(person) }));
      const correct = points.filter(p => (p.x > 0 ? 1 : -1) === p.label);
      return {
        points, matches:correct.length, n:points.length,
        challenge:correct.filter(p => p.label === 1).length,
        threat:correct.filter(p => p.label === -1).length
      };
    });
  }
  function experiment(alignment = -100) {
    const models = fit(cohort(1061,100));
    return {
      familiar:evaluate(cohort(2307,100), models),
      transfer:evaluate(cohort(3941,alignment), models)
    };
  }
  if (typeof module === "object" && module.exports) {
    module.exports = {cohort,fit,evaluate,experiment};
    return;
  }

  const host = document.getElementById("appraisal");
  host.innerHTML = `
    <div class="intro"><div>
      <div class="eyebrow">Synthetic study <span>/</span> Challenge and threat</div>
      <h1>Same heart rate. Different experience?</h1>
      <p>Two people have the same rise in heart rate. One sees a challenge, the other a threat. Can we tell them apart when the task changes? Matching heart rate alone cannot establish equal felt arousal.</p>
    </div></div>
    <div class="workbench">
      <div class="scope">
        <div class="scopehead"><strong>Cardiovascular index</strong>
          <div class="pair"><span><i class="teal"></i> Challenge</span><span><i class="orange"></i> Threat</span></div>
        </div>
        <div id="apPlot"></div>
        <div class="pair">Each dot represents one simulated person. Scores above zero predict challenge. The colors show the assigned appraisals.</div>
      </div>
      <div class="card controls">
        <div class="row"><h2>Change the task</h2><button class="link" id="apReset">Reset</button></div>
        <p>In training, movement tends to be higher during challenge. It distorts both cardiovascular measurements. Reverse that association or remove it in the new task.</p>
        <div class="delays"><div>
          <label for="apBias">More motion <output for="apBias" id="apMode"></output></label>
          <input type="range" min="-100" max="100" step="5" value="-100" id="apBias">
          <div class="row"><small>Threat</small><small>Neither</small><small>Challenge</small></div>
        </div></div>
        <div class="metrics" aria-live="polite">
          <div><small>Familiar task</small><strong id="apOld"></strong></div>
          <div><small>New task</small><strong id="apNew"></strong></div>
        </div>
        <p>These are different simulated groups. Try +100 and −100 to compare the same new group under two movement patterns. The prediction rule stays fixed.</p>
      </div>
    </div>
    <div class="card packet">
      <h2>What survives the change?</h2>
      <p>We fit each rule on 200 simulated people. Each test uses 200 other people, 100 per assigned appraisal. Heart-rate changes are exactly matched across labels. The rules never see a test label while fitting.</p>
      <div id="apScores" class="cards"></div>
      <p>The last rule can subtract the exact artifact because we wrote the simulator. In a real study we would need independent evidence of contamination. Removing everything associated with movement could erase a meaningful response.</p>
    </div>
    <details class="card"><summary>How the simulation works</summary>
      <p>The generator assigns a challenge (+1) or threat (−1) label first. Movement is the label times the slider setting divided by 100, plus noise. Training and the familiar task use +100. The two test cohorts are distinct. Moving the slider holds the new cohort’s underlying responses and noise fixed.</p>
      <p>Cardiac output (CO) change is 0.25 times the label plus noise. Total peripheral resistance (TPR) change is −0.25 times the label plus independent noise. We then add 0.75 times movement to CO and subtract it from TPR. These are invented units and effects. The generator simplifies the dependence between the two measures.</p>
      <p>For each rule we standardize changes from baseline with the training means and population standard deviations. The index is standardized CO change minus standardized TPR change. The ideal correction removes the planted contamination before standardization. The heart-rate rule uses only standardized heart-rate change. Positive scores predict challenge. Accuracy equals balanced accuracy here because classes have equal sizes.</p>
      <p>These are simulated appraisals. Here we match only heart-rate change, which does not establish equal subjective arousal. In a human study we would measure appraisal, pleasantness and intensity separately, allow mixed reports and test predictions in new people and tasks. No score here establishes how well physiology distinguishes human experiences.</p>
    </details>
    <div class="bridge"><div><h2>How would we test this in people?</h2>
    <p>Separate appraisal from pleasantness and intensity. Test new tasks and new laboratories.</p></div>
    <a href="docs/appraisal.md">Read the study design →</a></div>`;
  const el = id => document.getElementById(id);
  const pct = row => (100*row.matches/row.n).toFixed(1)+"%";
  function chart(familiar, transfer) {
    const rows = [familiar,transfer];
    const extent = Math.ceil(Math.max(...rows.flatMap(row => row.points.map(p=>Math.abs(p.x)))));
    const x = value => (310 + value*282/extent).toFixed(2);
    let svg = '<svg width="100%" viewBox="0 0 620 248" role="img" aria-label="Index scores in both tasks. Class-specific counts follow below.">';
    for (let i=0;i<2;i++) {
      const top = 120*i;
      const row = rows[i];
      svg += '<text x="10" y="'+(top+16)+'" fill="#ecf4ff" font-size="16">'+
        (i ? "New task" : "Familiar task")+' · '+row.matches+' of '+row.n+' correct</text>';
      for (const p of [-1,-0.5,0,0.5,1]) {
        const at = x(p*extent);
        svg += '<line x1="'+at+'" x2="'+at+'" y1="'+(top+24)+'" y2="'+(top+96)+
          '" stroke="'+(p===0 ? "#eef6ff" : "#344a68")+'"/>';
        svg += '<text x="'+at+'" y="'+(top+114)+'" fill="#b1c2db" text-anchor="middle" font-size="14">'+p*extent+'</text>';
      }
      row.points.forEach((point,j) => {
        const y = top + (point.label===1 ? 31 : 70) + (j*7%25);
        svg += '<circle cx="'+x(point.x)+'" cy="'+y+'" r="3" opacity=".8" fill="'+
          (point.label===1 ? "#51e2c6" : "#ffb574")+'"/>';
      });
    }
    return svg+'</svg>';
  }
  function render() {
    const value = Number(el("apBias").value);
    const { familiar,transfer } = experiment(value);
    const state = value ? (value<0 ? "Threat" : "Challenge")+" · "+(value>0 ? "+" : "")+value : "Neither · 0";
    el("apMode").textContent = state;
    el("apBias").setAttribute("aria-valuetext",state);
    el("apOld").textContent = pct(familiar[1]);
    el("apNew").textContent = pct(transfer[1]);
    el("apPlot").innerHTML = chart(familiar[1],transfer[1]);
    el("apScores").innerHTML = ["Heart rate alone","CO and TPR index","Ideal artifact correction"].map((name,k) =>
      '<article class="card"><strong>'+name+'</strong>'+
      [familiar[k],transfer[k]].map((row,i) =>
        '<p>'+(i?"New":"Familiar")+' · <strong>'+pct(row)+'</strong><br><small>Correct out of 100 per group<br>Challenge '+row.challenge+' · Threat '+row.threat+'</small></p>'
      ).join("")+'</article>').join("");
  }
  el("apBias").oninput = render;
  el("apReset").onclick = () => { el("apBias").value="-100"; render(); };
  render();
})();
