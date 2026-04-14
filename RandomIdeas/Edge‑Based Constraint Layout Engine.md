# Edge‑Based Constraint Layout Engine  
*A prototype architecture for a force‑driven, edge‑centric UI layout system*

---

## 🧠 Overview

This project explores a new layout paradigm where **widgets are rectangles**, and **each edge behaves like an independent agent** with:

- properties  
- strengths  
- relationships  
- masks  
- attraction/repulsion forces  

Instead of traditional rule‑based layout (Flexbox, Grid) or heavy constraint systems (AutoLayout), this model treats layout as a **geometric interaction field**. Widgets influence each other through their edges, and the layout emerges from equilibrium.

This approach aims to make layout:

- more intuitive  
- easier to tune  
- more visual  
- more flexible  
- more unified across layout, snapping, docking, and positioning  

---

## 🎯 Core Concepts

### 1. **Widgets as Rectangles**
Each widget has:

- position: `x`, `y`  
- size: `w`, `h`  
- four edges: `left`, `right`, `top`, `bottom`  

### 2. **Edges as First‑Class Objects**
Each edge stores:

- `strength` — how strongly it enforces its preference  
- `mask` — which other edges it interacts with  
- `target` — another edge or a function returning a desired position  
- `properties` — spacing, alignment, repulsion, etc.  

### 3. **Strength‑Driven Behavior**
Strength determines priority:

- **High strength** → rigid alignment  
- **Medium strength** → flexible but stable  
- **Low strength** → soft attraction  
- **Very low strength** → “gravity” or snapping zones  

This makes tuning layout feel like adjusting sliders rather than rewriting rules.

### 4. **Layer Masks**
Masks control which edges interact:

- cursor bounded to window  
- floating panels avoid each other  
- tooltips only avoid their parent  
- drag‑and‑drop reflow only affects siblings  

This prevents global constraint tangles.

### 5. **Snapping & Docking via Gravity Fields**
Snapping is implemented as:

- weak attraction at a distance  
- strong attraction when close  
- stable equilibrium when aligned  

Docking becomes a natural force instead of a special‑case system.

### 6. **Event‑Driven Solving**
The solver runs **only when something changes**:

- widget moved  
- size changed  
- edge property updated  
- window resized  

No continuous physics simulation is required.

### 7. **Baked Defaults**
To reduce memory:

- widgets store only differences from default edge profiles  
- a baking pass compresses the layout tree  
- solver reads the baked representation  

---

## 🧮 Solver Architecture (Prototype)

A simple relaxation solver is enough for early experiments:

1. For each iteration:
   - For each widget:
     - For each edge:
       - If it has a target and masks match:
         - Compute delta  
         - Apply force proportional to strength  

2. Repeat for a small number of iterations (e.g., 5–10)

3. Stop when stable or after max iterations

This is intentionally simple — the goal is to explore behavior, not optimize yet.

---

## 🧪 Development Setup (p5.js)

p5.js is ideal for rapid prototyping:

- instant visual feedback  
- easy drawing  
- easy mouse interaction  
- no build system  
- runs in any browser  

### 📁 Project Structure

```
/prototype
  index.html
  sketch.js
  widget.js
  edge.js
  solver.js
  README.md
```

### 📄 index.html

```html
<!DOCTYPE html>
<html>
  <head>
    <meta charset="utf-8" />
    <script src="https://cdnjs.cloudflare.com/ajax/libs/p5.js/1.9.0/p5.min.js"></script>
    <script src="widget.js"></script>
    <script src="edge.js"></script>
    <script src="solver.js"></script>
    <script src="sketch.js"></script>
  </head>
  <body></body>
</html>
```

### 📄 sketch.js (minimal example)

```js
let widgets = [];

function setup() {
  createCanvas(900, 600);

  widgets.push(new Widget(100, 100, 150, 80));
  widgets.push(new Widget(300, 200, 150, 80));

  // Example: make widget 2 attracted to widget 1
  widgets[1].edges.left.target = () => widgets[0].x + widgets[0].w;
  widgets[1].edges.left.strength = 0.2;
}

function draw() {
  background(240);

  solve(widgets);

  for (let w of widgets) {
    w.draw();
  }
}
```

---

## 🧱 Next Steps

- Implement snapping zones  
- Add repulsion forces  
- Add layer masks  
- Visualize forces and edges  
- Add drag‑and‑drop interaction  
- Experiment with docking behavior  
- Add a baking system for defaults  

---

## 🚀 Goal

The long‑term goal is to evaluate whether this edge‑centric, force‑driven layout model can:

- simplify UI layout logic  
- unify layout + snapping + docking  
- reduce developer cognitive load  
- provide more intuitive tuning  
- support complex adaptive layouts  

This prototype is the first step toward exploring that possibility.