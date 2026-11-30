"use strict";
const sel = document.querySelector("#case"), fields = document.querySelector("#fields");
const cases = Array.from(document.querySelectorAll(".case"));
function selectCase(i) {
  i = (i + cases.length) % cases.length;
  sel.value = String(i);
  cases.forEach((c,j) => c.hidden = i !== j);
}
sel.onchange = () => selectCase(Number(sel.value));
document.querySelector("#prev").onclick = () => selectCase(Number(sel.value)-1);
document.querySelector("#next").onclick = () => selectCase(Number(sel.value)+1);
fields.onchange = () => document.querySelectorAll(".case [data-kind]").forEach(e => {
  e.hidden = fields.value !== "all" && e.dataset.kind !== fields.value;
});
const tabs = Array.from(document.querySelectorAll("nav button"));
tabs.forEach(b => b.onclick = () => tabs.forEach(t => {
  t.setAttribute("aria-pressed", String(t === b));
  document.getElementById(t.dataset.tab).hidden = t !== b;
}));
const dlg = document.querySelector("#lightbox");
document.querySelectorAll("[data-zoom]").forEach(b => b.onclick = () => {
  const im = b.querySelector("img"), big = document.querySelector("#enlarged");
  big.src = im.src; big.alt = im.alt; dlg.showModal();
});
document.querySelector("#close").onclick = () => dlg.close();
dlg.onclick = e => { if(e.target===dlg) dlg.close(); };
