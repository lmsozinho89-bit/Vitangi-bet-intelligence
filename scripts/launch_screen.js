"use strict";
(function(){
  if(document.getElementById("vbi-launch")) return;
  const screen=document.createElement("section");
  screen.id="vbi-launch";
  screen.setAttribute("aria-label","VITANGI BET INTELLIGENCE launch screen");
  screen.innerHTML='<div class="vbi-launch-inner"><div class="vbi-launch-kicker">Football intelligence platform</div><h1 class="vbi-launch-title">VITANGI BET <span>INTELLIGENCE</span></h1><p class="vbi-launch-tag">Intelligence. Analysis. Predictions.</p><div class="vbi-launch-art" aria-hidden="true"><div class="vbi-launch-robot">🤖</div><div class="vbi-launch-ball">⚽<div class="vbi-launch-crown">♛</div></div></div><div class="vbi-launch-features"><div class="vbi-launch-feature"><b>OVER 1.5 GOALS</b><span>Goal probability</span></div><div class="vbi-launch-feature"><b>STRAIGHT WIN</b><span>Match outcome</span></div><div class="vbi-launch-feature"><b>BTTS</b><span>Both teams score</span></div><div class="vbi-launch-feature"><b>ADVANCED STATS</b><span>Evidence-led analysis</span></div></div><button id="vbi-enter" type="button">ENTER DASHBOARD</button><div class="vbi-launch-footer">WIN SMARTER</div></div>';
  document.body.prepend(screen);
  const enter=document.getElementById("vbi-enter");
  enter.addEventListener("click",function(){screen.hidden=true;document.querySelector("main.wrap")?.scrollIntoView({block:"start"});});
})();