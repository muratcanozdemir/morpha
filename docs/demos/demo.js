/* The demo pages: each control picks one of the images that scripts/gen_demos.py computed with
   morpha. The choice is kept in the URL fragment, so a view can be linked to. */
(() => {
  const images = new URL("img/", document.currentScript.src);
  const AREAS = [1, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120];
  const DEPTHS = [1, 2, 4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 60];
  const choice = (name, label, values, initial) => ({ name, label, values, initial });
  const slider = (name, label, values, initial) => ({ name, label, values, initial, slider: true });

  const DEMOS = {
    morphology: {
      controls: [
        choice("op", "Operator", ["erosion", "dilation", "opening", "closing", "gradient"], "opening"),
        choice("se", "Element", ["disk", "square", "cross", "line"], "disk"),
        slider("r", "Radius", [1, 2, 3, 4, 5, 6, 7, 8], 5),
      ],
      panels: (s) => [
        ["camera", "Input"],
        [`${s.op}-${s.se}-${s.r}`, `G${s.op[0].toUpperCase()}${s.op.slice(1)}, ${s.se} of radius ${s.r}`],
      ],
    },
    area: {
      controls: [
        choice("op", "Filter", ["opening", "closing"], "opening"),
        slider("area", "Area threshold (pixels)", AREAS, 640),
        choice("show", "Show", ["result", "removed"], "result"),
      ],
      panels: (s) => [
        ["coins", "Input"],
        s.show === "removed"
          ? [`area-${s.op}-${s.area}-removed`, `What the area ${s.op} removes (contrast x4)`]
          : [`area-${s.op}-${s.area}`, `GArea${s.op[0].toUpperCase()}${s.op.slice(1)}, area ${s.area}`],
      ],
    },
    watershed: {
      controls: [slider("h", "Ignore minima shallower than h", DEPTHS, 40)],
      panels: (s, regions) => [
        ["watershed-gradient", "Gradient of the input (GGradient)"],
        [`watershed-${s.h}`, `Watershed after GHMinima, h = ${s.h}: ${regions[s.h]} regions`],
      ],
    },
  };

  async function start(root) {
    const demo = DEMOS[root.dataset.demo];
    const regions =
      root.dataset.demo === "watershed" ? await (await fetch(new URL("regions.json", images))).json() : {};
    const fragment = new URLSearchParams(location.hash.slice(1));
    const state = {};
    const bar = document.createElement("div");
    bar.className = "demo__controls";
    const panels = document.createElement("div");
    panels.className = "demo__panels";
    const figures = [0, 1].map(() => {
      const figure = document.createElement("figure");
      figure.append(document.createElement("img"), document.createElement("figcaption"));
      panels.append(figure);
      return figure;
    });

    const draw = () => {
      demo.panels(state, regions).forEach(([file, caption], i) => {
        const img = figures[i].firstChild;
        img.src = new URL(`${file}.png`, images);
        img.alt = caption;
        figures[i].lastChild.textContent = caption;
      });
    };

    for (const c of demo.controls) {
      const asked = c.values.find((v) => String(v) === fragment.get(c.name));
      state[c.name] = asked ?? c.initial;
      const label = document.createElement("label");
      label.textContent = c.label;
      const input = document.createElement(c.slider ? "input" : "select");
      if (c.slider) {
        input.type = "range";
        input.min = 0;
        input.max = c.values.length - 1;
        input.value = c.values.indexOf(state[c.name]);
      } else {
        for (const v of c.values) input.add(new Option(v, v));
        input.value = state[c.name];
      }
      const shown = document.createElement("output");
      shown.textContent = c.slider ? state[c.name] : "";
      input.addEventListener("input", () => {
        state[c.name] = c.slider ? c.values[input.value] : input.value;
        if (c.slider) shown.textContent = state[c.name];
        history.replaceState(null, "", "#" + new URLSearchParams(state));
        draw();
      });
      label.append(input, shown);
      bar.append(label);
    }
    root.replaceChildren(bar, panels);
    draw();
  }

  const run = () => document.querySelectorAll("[data-demo]").forEach(start);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run);
  else run();
})();
