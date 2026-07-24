# **Semantic Programming Paradigm — Core Specification**

## **1. Overview**
Semantic programming is a paradigm where functions are expressed as **pipelines of semantic intent**, rather than imperative control flow.  
Instead of loops, branches, and mutation, functions are composed from a small set of **semantic operators** that describe *what the function means*, not *how it executes*.

Semantics operate on **semantic state**, not on raw values.  
Errors are **values**, not exceptions.  
Execution is **phase‑agnostic**: semantics run whenever information is available.

---

# **2. Function‑Level Semantic Operators (Final Set)**

These are the universal semantics used *inside* a function.  
They do not overlap with container semantics (`map`, `filter`, `reduce`) and they do not depend on domain‑specific logic.

---

## **2.1 guard**  
A semantic constraint that rejects invalid state.

### **Intent**
> “If this condition fails, the function cannot proceed.”

### **Behavior**
- If condition holds → return original state  
- If condition fails → return **Issue value**  
- Pipeline stops immediately  
- Issues can be chained

### **Examples**
- invalid parameter  
- out‑of‑bounds  
- missing field  
- impossible state  

---

## **2.2 normalize**  
Canonicalizes the semantic state before the function proceeds.

### **Intent**
> “Prepare the input into a clean, canonical form.”

### **Behavior**
- Always transforms state  
- No rejection  
- Runs early in pipeline

### **Examples**
- clamp values  
- reorder arguments  
- fill defaults  
- sanitize input  
- canonicalize coordinate systems  

---

## **2.3 transform**  
Rewrites the semantic state.

### **Intent**
> “Modify or derive new semantic state.”

### **Behavior**
- Produces new state  
- Does not reject  
- Equivalent to assignment/update in imperative languages

### **Examples**
- update object fields  
- compute derived quantities  
- modify simulation state  
- rewrite arguments  

---

## **2.4 lower**  
Rewrites one semantic operation into another.

### **Intent**
> “This semantic is implemented by another semantic.”

### **Behavior**
- Replaces current semantic op  
- Used for DSL lowering  
- Used for semantic sugar expansion  
- Used for high‑level → low‑level rewrite

### **Examples**
- fluid surface → marching cubes  
- DSL call → core call  
- semantic sugar → primitive semantics  

---

## **2.5 relax**  
Conditional update used in optimization or refinement.

### **Intent**
> “Update state only if the new state is better.”

### **Behavior**
- Applies update only when condition improves state  
- Often paired with `guard`  
- Used in iterative algorithms

### **Examples**
- DP transitions  
- graph relaxations  
- solver updates  
- physics constraints  

---

## **2.6 iterate**  
Repeatedly applies a transform until a condition or fixed point.

### **Intent**
> “Repeat this semantic until stable.”

### **Behavior**
- Repeated transform  
- No explicit loops  
- No recursion  
- Stops when condition met

### **Examples**
- solver iterations  
- refinement passes  
- constraint propagation  
- physics integration  

---

## **2.7 compose**  
Chains multiple semantic operators into a pipeline.

### **Intent**
> “Build a semantic pipeline from multiple semantics.”

### **Behavior**
- Flattens pipeline  
- Optimizes ordering  
- Produces a single prototype

### **Examples**
- normalize → guard → transform → lower  
- guard → transform → relax  
- normalize → lower → iterate  

---

# **3. Semantic Pipeline Execution Model**

A function is expressed as:

```
compose(
    normalize,
    guard,
    transform,
    relax,
    iterate,
    lower
)
```

Execution is **value‑driven**, not phase‑driven:

- If information is available → semantic runs  
- If information is not available → semantic is deferred  
- No distinction between compile‑time and runtime  

Errors are **Issue values**, not exceptions.

---

# **4. Error Semantics**

### **Issue Value**
A structured semantic value containing:

- error code  
- opcode  
- message  
- optional chained issues  

### **Produced by**
- `guard`  
- any semantic that detects invalid state  

### **Propagation**
- stops pipeline  
- can be chained  
- can be merged  
- can be returned  

---

# **5. Example: Fluid Surface Reconstruction**

```alchemy
FluidSurface.compose(
    FluidSurface.normalize,     // canonicalize particles
    FluidSurface.guard,         // reject invalid particles
    FluidSurface.lower,         // particles → scalar field
    FluidSurface.transform,     // extract surface cells
    FluidSurface.lower          // surface cells → triangles
)
```

This expresses the entire function as semantic intent.

---

# **6. Example: LRU Cache**

```alchemy
LRU.compose(
    LRU.normalize,              // canonicalize entries
    LRU.guard,                  // reject invalid capacity
    LRU.transform,              // update or insert
    LRU.relax,                  // eviction condition
    LRU.transform               // remove oldest
)
```

Again, no loops, no branching — pure semantic intent.

---

# **7. Summary Table**

| Semantic | Purpose | Rejects? | Typical Use |
|---------|---------|----------|-------------|
| **guard** | reject invalid state | yes | parameter checks, constraints |
| **normalize** | canonicalize state | no | input cleanup |
| **transform** | rewrite state | no | updates, derived values |
| **lower** | rewrite semantic op | no | DSL lowering |
| **relax** | conditional update | no | DP, graph, solvers |
| **iterate** | repeated transform | no | refinement loops |
| **compose** | build pipeline | no | function definition |

---

# **8. Final Notes**

This semantic vocabulary is:

- **minimal**  
- **universal**  
- **domain‑agnostic**  
- **phase‑agnostic**  
- **AI‑friendly**  
- **non‑redundant**  
- **expressive enough for engineering and algorithms**