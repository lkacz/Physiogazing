/* Case review is entirely local. Only explicitly requested observations leave via Save. */
(() => {
  "use strict";
  const V = Evidence;
  const $ = id => document.getElementById(id);
  const number = x => (x>0 ? "+" : "")+x.toFixed(1)+" s";
  const toolNames = {clock:"Check the clocks", replay:"Check the processing", repeat:"Repeat the recording"};
  const outcomes = {
    response:"Both calibration paths are stable. In this simulation, the response itself changes.",
    clock:"The relative timing of the two device clocks changed. Processing added no shift.",
    processing:"The device clocks agree. A change in the processing path explains the shift.",
    mixed:"Both the simulated response and the clock difference change. Correcting the clock leaves a smaller response.",
    missing:"The processing calibration is missing. Agreement between clocks alone cannot identify the cause.",
    unstable:"The clock measurements disagree. A fixed timing correction would be unjustified."
  };
  let position = 0, current, token, checks, locked, pending, log;
  const palette = ["#51e2c6","#ffb574"];
  function plot(svg,curves,shade=false) {
    const w=svg.clientWidth, h=svg.clientHeight;
    if (!w || !h) return;
    let html="";
    for (let k=0;k<=4;k++) {
      html+='<line class="grid" y1="'+h*k/4+'" y2="'+h*k/4+'" x1="0" x2="'+w+'"/>'+
        '<line class="grid" x1="'+w*k/4+'" x2="'+w*k/4+'" y1="0" y2="'+h+'"/>';
    }
    if (shade) html+='<rect x="'+(w*2/3)+'" width="'+(w/5)+'" height="'+h+'" fill="#ffb574" opacity=".14"/>';
    for (const {points,color,faded} of curves) {
      const pairs=points.map(([t,y])=>(w*t).toFixed(2)+","+(h*(0.5-y/6)).toFixed(2)).join(" ");
      html+='<polyline class="wave" opacity="'+(faded ? 0.22 : 1)+'" stroke="'+color+'" points="'+pairs+'"/>';
    }
    svg.innerHTML=html;
  }
  function render() {
    current.observed.forEach(({belt,hr},i) => {
      const name=i ? "B":"A";
      const arr = vs=>vs.slice(0,101).map((v,k)=>[k/100,v]);
      $("delay"+name).textContent="Delay "+number(i?current.estimate.b:current.estimate.a);
      plot($("view"+name),[{points:arr(belt),color:palette[0]},
        {points:arr(hr.map(x=>(x-72)/4)),color:palette[1]}]);
    });
  }
  function resetPending() {
    pending=null;
    $("acceptAction").disabled=true;
    $("actionStatus").textContent="";
  }
  function detail(key) {
    const evidence=current.evidence[key];
    if (key==="repeat") return "Same equipment · "+number(evidence.change)+" change";
    if (!evidence) return "No calibration available";
    const value=V.evaluate(evidence);
    return value===null ? "Unstable timing · no reliable estimate" :
      "Shift "+number(value)+" · 4 of 5 pulses agree";
  }
  function redraw() {
    resetPending();
    $("budget").textContent=locked ? "Locked" : (2-checks.length)+" left";
    const box=$("options");
    box.replaceChildren();
    for (const key of Object.keys(toolNames)) {
      const active=checks.includes(key);
      const button=document.createElement("button");
      button.id="ask-"+key;
      button.disabled=locked || active || checks.length>=2;
      button.className=active ? "item taken":"item";
      const title=document.createElement("strong"),sub=document.createElement("span");
      title.textContent=(active ? "✓ " : "")+toolNames[key];
      sub.textContent=active ? detail(key) : V.tools[key];
      button.append(title,sub);
      button.onclick=()=>collect(key,"reviewer");
      box.append(button);
    }
    $("calValues").replaceChildren();
    for (const key of checks) {
      if (key==="repeat" || !current.evidence[key]) continue;
      const {a,b} = current.evidence[key];
      const line=document.createElement("p");
      line.textContent=(key==="clock" ? "Clock" : "Processing")+" · B − A in seconds · "+
        a.map((x,i)=>V.round(b[i]-x).toFixed(3)).join(", ");
      $("calValues").append(line);
    }
    $("pulseData").hidden=!$("calValues").childElementCount;
    $("measurement").textContent = locked ? "Decision recorded. Review the explanation below." :
      checks.length===2 ? "No checks left. Make a prediction or choose Unresolved." :
      "Use the two checks that best distinguish the explanations.";
    for (const id of ["lock","decision","sendCase","reviewAction","request"]) $(id).disabled=locked;
    syncDecision();
  }
  function syncDecision() {
    const defer=$("decision").value==="unresolved";
    $("forecast").disabled=locked || defer;
    if (defer) $("forecast").value="";
    $("tip").textContent=locked ? "" : "Use 0.2 s steps. Choose Unresolved if the checks cannot support an explanation.";
  }
  function collect(key,by) {
    if (locked || checks.includes(key) || checks.length===2) return;
    checks.push(key);
    log.push({check:key,by});
    $("request").value="";
    redraw();
  }
  function start(next) {
    position=next;
    const index=Math.floor(position/V.worlds.length)%9999+1;
    current=V.build(index,V.worlds[position%V.worlds.length]);
    token=Array.from(crypto.getRandomValues(new Uint8Array(8)),n=>n.toString(16).padStart(2,"0")).join("");
    checks=[]; log=[]; locked=false;
    $("caseLabel").textContent="Case "+String(position+1).padStart(2,"0");
    $("obs").textContent=number(current.estimate.change);
    $("decision").value="";
    $("forecast").value="";
    $("outcome").hidden=true;
    $("request").value="";
    $("pulseData").open=false;
    $("request").placeholder=JSON.stringify({id:token,check:"clock"});
    render(); redraw();
  }
  function reveal() {
    if (locked) return;
    const decision=$("decision").value;
    const prediction=decision==="unresolved" ? null : $("forecast").valueAsNumber;
    if (!decision || (prediction!==null && (!Number.isFinite(prediction) || !$("forecast").validity.valid))) {
      $("tip").textContent="Select an explanation and enter a change between −6 and +6 seconds in steps of 0.2, or select Unresolved.";
      return;
    }
    const result=V.grade(current,checks,decision,prediction);
    const unresolved=current.target==="unresolved";
    locked=true;
    log.push({decision,prediction,result});
    redraw();
    const complete=checks.includes("clock") && checks.includes("replay");
    $("verdict").textContent = result.correct ?
      (unresolved ? "Correct to withhold judgment" : "Explanation and prediction supported") :
      !complete && !unresolved ? "A decisive check was missed" :
      result.supported ? "Explanation supported, prediction missed" : "The evidence calls for a different decision";
    $("reason").textContent=(complete ? "" : "The full calibration record is now available. ")+outcomes[current.world];
    $("audit").textContent = "Clock and processing checks are both required to attribute a change. "+
      detail("clock")+" (clocks) · "+detail("replay")+" (processing). "+
      (unresolved ? "The reference decision is Unresolved. No forecast is scored." :
        "Calibrated rerun "+number(current.replication.change)+". A prediction within 0.2 s counts as a match.");
    $("outcome").hidden=false;
    $("outcome").focus({preventScroll:true});
    $("outcome").scrollIntoView({block:"nearest"});
  }
  for(const [key,title] of Object.entries(V.labels)) $("decision").add(new Option(title,key));
  $("decision").onchange=syncDecision;
  $("lock").onclick=reveal;
  $("restart").onclick=()=>start(position);
  $("newCase").onclick=()=>{ start(position+1); window.scrollTo(0,0); };
  $("twin").onclick=()=>{
    const size=V.worlds.length;
    start(position-position%size+(position+1)%size);
    window.scrollTo(0,0);
  };
  $("sendCase").onclick=()=>save(V.packet(current,token,checks),"evidence-"+token);
  $("request").oninput=resetPending;
  $("reviewAction").onclick=()=>{
    resetPending();
    try {
      pending=V.parse($("request").value,token,checks);
      $("actionStatus").textContent=pending.check ?
        "This uses one choice to run “"+toolNames[pending.check]+"”." :
        "Load “"+V.labels[pending.decision]+"”"+(pending.prediction===null ? "" : " with "+pending.prediction+" s")+" for review.";
      $("acceptAction").disabled=false;
    } catch (e) { $("actionStatus").textContent=e.message; }
  };
  $("acceptAction").onclick=()=>{
    if (!pending || locked) return;
    if (pending.check) {
      collect(pending.check,"external proposal");
      $("actionStatus").textContent="Check applied. Download the updated challenge for the next turn.";
    } else {
      log.push({externalDecision:pending.decision,prediction:pending.prediction});
      $("decision").value=pending.decision;
      $("forecast").value=pending.prediction ?? "";
      syncDecision();
      resetPending();
      $("decision").focus();
    }
  };
  $("saveLog").onclick=()=>{
    if (!locked) return;
    save({synthetic:true,case:position+1,record:V.packet(current,token,checks),log,
      reference:current.target,fullEvidence:current.evidence,
      replication:current.target==="unresolved" ? null : current.replication},"review-"+token);
  };

  // Reconstruct the synthetic desktop example, after the isolated spike was filled.
  const beats=[];
  for (let second=120;second<240;second+=4) {
    let ms=second*1000;
    const fast=second>=200 && second<224;
    const intervals=fast ? [600,580,560,555,550,570,585] : [660,680,680,680,660,640];
    const pressures=[118,120,122,124,122,120,121];
    intervals.forEach((dt,i)=>{
      beats.push({t:(ms-120000)/120000,hr:Math.round(60000/dt),sbp:pressures[i]+(fast?20:0),fast});
      ms+=dt;
    });
  }
  const scenarios=[
    ["Automated pass","Keep the flagged interval","A pressure step survives the automated pass","Mean pressure rises by 4.516 mmHg. The engine flagged the step for review and corrected an isolated spike elsewhere."],
    ["Pressure only","Exclude 24 s from pressure","All 186 heartbeats survive","Removing 42 contaminated pressure readings restores the pressure mean. Heart rate still rises by 18.387 bpm."],
    ["Both channels","Exclude the interval everywhere","42 valid heartbeats disappear","The same exclusion removes the fastest part of the task. Heart rate now appears to rise by 15 bpm, understating the simulated increase by 3.387 bpm."]
  ];
  let selected=0;
  function desktop() {
    for (const [k,name] of ["hr","sbp"].entries()) {
      const omit=selected===2 || (selected===1 && k===1);
      const used=beats.filter(b=>!omit || !b.fast);
      const curves=[0,1,2].map((j)=>({
        points:beats.filter(b=>(b.fast ? 1 : b.t<2/3 ? 0 : 2)===j).map(b=>[b.t,(b[name]-(k?131:98))/(k?6:5)]),
        color:palette[k],faded:omit && j===1
      }));
      plot($(name+"Plot"),curves,true);
      $(name+"Mean").textContent=E.mean(used.map(b=>b[name])).toFixed(3)+" · "+used.length+" beats";
    }
    $("effectTitle").textContent=scenarios[selected][2];
    $("impact").textContent=scenarios[selected][3];
    Array.from($("scenarios").children).forEach((b,i)=>b.setAttribute("aria-pressed",String(i===selected)));
  }
  scenarios.forEach(([title,detail],i)=>{
    const b=document.createElement("button");
    b.className="item";
    const strong=document.createElement("strong"),sub=document.createElement("span");
    strong.textContent=title; sub.textContent=detail;
    b.append(strong,sub);
    b.onclick=()=>{selected=i; desktop();};
    $("scenarios").append(b);
  });
  start(0);
  desktop();
  const observer=new ResizeObserver(()=>{render();desktop();});
  for (const id of ["viewA","hrPlot"]) observer.observe($(id));
})();
