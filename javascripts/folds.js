// Use the saved outer folds. The displayed set includes the pipeline minimum.
(() => {
  const panel = document.createElement("section");
  panel.className = "sk-folds";
  panel.setAttribute("aria-label", "Selection across five folds");
  panel.innerHTML = `
    <div class="sk-filters">
      <label>Dataset <select name="dataset"></select></label>
      <label>Method <select name="method"></select></label>
    </div>
    <p aria-live="polite"></p>
    <table class="sk-matrix">
      <thead><tr><th scope="col">Feature</th>
        ${[1, 2, 3, 4, 5].map(i => `<th scope="col" aria-label="Fold ${i}">${i}</th>`).join("")}
      </tr></thead>
      <tbody></tbody>
    </table>
    <button type="button" aria-expanded="false"></button>`;
  document.getElementById("run").before(panel);

  const datasets = window.skselectFolds;
  const dataset = panel.querySelector("[name=dataset]");
  const method = panel.querySelector("[name=method]");
  const summary = panel.querySelector("p");
  const table = panel.querySelector("tbody");
  const more = panel.querySelector("button");
  const labels = {gain: "Gain", cpi: "CPI", knockoffs: "Knockoff+", boruta_shap: "Boruta-SHAP"};
  const current = () => datasets.find(d => d.dataset === dataset.value);
  for (const d of datasets) {
    dataset.add(new Option(d.dataset[0].toUpperCase() + d.dataset.slice(1), d.dataset));
  }

  function show(expanded = false) {
    const record = current().results.find(r => r.method === method.value);
    const features = Object.keys(record.frequency);
    const empty = record.empty_before_floor;
    summary.textContent = `Mean of ${record.mean_selected.toFixed(1)} columns used per fold · ` +
      `${empty} of 5 folds needed the minimum`;
    table.replaceChildren();
    for (const feature of features.slice(0, expanded ? features.length : 7)) {
      const row = table.insertRow();
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = feature;
      row.append(heading);
      for (const fold of record.folds) {
        const cell = row.insertCell();
        const kept = fold.selected.includes(feature);
        const state = !kept ? "absent" : fold.raw_count ? "selected" : "fallback";
        cell.dataset.state = state;
        cell.title = `${feature}, fold ${fold.fold}: ${state}`;
        cell.setAttribute("aria-label", cell.title);
        cell.textContent = {selected: "■", fallback: "+", absent: "–"}[state];
      }
    }
    more.hidden = features.length <= 7;
    more.setAttribute("aria-expanded", String(expanded));
    more.textContent = expanded ? "Show fewer columns" : `Show all ${features.length} columns used`;
  }

  function changeDataset() {
    const prior = method.value;
    method.replaceChildren();
    for (const {method: key} of current().results) {
      if (key !== "all") method.add(new Option(labels[key], key, false, key === prior));
    }
    show();
  }

  dataset.addEventListener("change", changeDataset);
  method.addEventListener("change", () => show());
  more.addEventListener("click", () => show(more.getAttribute("aria-expanded") !== "true"));
  dataset.value = "wisconsin";
  changeDataset();
})();
