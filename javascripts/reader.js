// All assets are local. Keep the original TeX visible if rendering fails.
for (const el of document.querySelectorAll(".arithmatex")) {
  const text = el.textContent.trim();
  const displayMode = text.startsWith("\\[");
  try {
    katex.render(text.slice(2, -2), el, {
      displayMode,
      throwOnError: true,
      trust: false,
      output: "htmlAndMathml"
    });
    if (displayMode && el.scrollWidth > el.clientWidth) {
      el.tabIndex = 0;
      el.setAttribute("aria-label", "Equation, scroll horizontally");
    }
  } catch (error) {
    el.dataset.mathError = "true";
    console.error(error);
  }
}
