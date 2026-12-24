// The ten signal columns are paired in order with proxies x10 through x19.
const demo = document.querySelector("[data-lab]");
const corr = demo.querySelector("select");
const methods = demo.querySelectorAll("[data-method]");
const chart = demo.querySelector(".sk-chart");
const summary = demo.querySelector(".sk-summary");

function drawPairs() {
  const method = demo.querySelector('[aria-pressed="true"]').dataset.method;
  const row = window.skselectResults.find(
    r => r.method === method && r.rho === Number(corr.value)
  );
  chart.replaceChildren();
  for (let j = 0; j < 10; j++) {
    const [signal, proxy] = [row.counts[j], row.counts[j + 10]];
    const pair = document.createElement("div");
    pair.className = "sk-pair";
    pair.tabIndex = 0;
    pair.setAttribute("role", "img");
    pair.setAttribute("aria-label", `Signal x${j} selected ${signal} times, proxy x${j+10} selected ${proxy} times`);
    pair.innerHTML = `<i style="--n:${signal}"></i><i style="--n:${proxy}"></i>
      <span>x${j}</span><b aria-hidden="true">x${j} · ${signal}/12<br>x${j+10} · ${proxy}/12</b>`;
    chart.append(pair);
  }
  const pct = rate => (100 * rate).toFixed(1) + "%";
  summary.innerHTML = `<span>Signals <strong>${pct(row.power_mean)}</strong></span>
    <span>Proxies <strong>${pct(row.collinear_fpr_mean)}</strong></span>`;
}

for (const button of methods) {
  button.addEventListener("click", () => {
    for (const other of methods) other.setAttribute("aria-pressed", String(other === button));
    drawPairs();
  });
}
corr.addEventListener("change", drawPairs);
drawPairs();
