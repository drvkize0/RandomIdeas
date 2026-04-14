# **Alchemy Engine: Data‑Driven UI Generation, Partial Evaluation, and NRI Ecosystem**

## **Overview**
Alchemy is a language and engine designed with a radical principle:

> **Engine developers, game developers, and modders are all first‑class users.**

To support this, Alchemy provides:
- A reflective, strongly‑typed language where **types are values**  
- A VM with **opportunistic partial evaluation**  
- A **retained‑mode UI system** generated from data  
- A **theme system** that overrides UI logic and appearance safely  
- A global **NRI (Named Resource Identifier)** system for documentation, discovery, and distribution  

This document describes how these systems work together to create a unified, mod‑friendly, high‑performance UI pipeline.

---

# **1. Alchemy’s Execution Model**

## **1.1 Types Are Values**
In Alchemy:
- Every value carries a type  
- Types themselves are objects  
- Types have members, metadata, and decorators  
- Types can be constructed dynamically  
- Types can be modified by decorators  

This makes the type system fully reflective and programmable.

## **1.2 Opportunistic Partial Evaluation**
Alchemy evaluates expressions **as soon as all inputs are known** and **no side‑effects are deferred**.

Examples:
- `a + b` is computed immediately if both are known  
- If either is unknown, the VM emits instructions  
- Decorators run immediately  
- Reflection runs immediately  
- Type construction runs immediately  

This creates a natural “compile‑time” without a separate compiler phase.

---

# **2. UI Generation from Data**

## **2.1 The Core Idea**
UI is not written manually.  
Instead:

> **Data structures describe their own UI through metadata.  
> A UI generator reflects on the data type and produces a UI type.  
> Themes enhance or override the generated UI.**

This creates a pipeline:

```
Data → UI Metadata → UI Type → Themed UI → Runtime UI
```

## **2.2 Marking Data for UI Generation**
Developers annotate data with decorators:

```alchemy
auto PlayerStats = {
    @auto_ui
    .health = 100,

    @auto_ui
    .mana = 50,

    @auto_ui
    .inventory = [Item]
};
```

Decorators attach metadata to the type object.

## **2.3 UI Generator**
A UI generator inspects the data type:

```alchemy
auto UIGenerator = (auto type) {
    auto members = type.Members
        .filter("auto_ui")
        .map((auto member) {
            auto dataType = typeof(member);
            auto uiType = resolveUIElementType(dataType);
            return { .name = member.name, .type = uiType };
        });

    return { .Members = members };
};
```

This produces a **new type** describing the UI.

## **2.4 Instantiating the UI**
```alchemy
PlayerStats stats = ...;
UIGenerator(typeof(stats)) stats_ui = { ... };
```

The UI type is generated **before runtime**, thanks to partial evaluation.

---

# **3. Themes as First‑Class UI Logic Providers**

## **3.1 Themes Override Appearance and Behavior**
Themes can override:
- widget types  
- colors  
- animations  
- layout  
- behavior (unless protected by `const`)  

Example:

```alchemy
theme.apply("@uiProgressBar", {
    .color = Color.Green,
    .animateOnChange = true
});
```

## **3.2 Themes Are Safe**
Critical logic can be protected:

```alchemy
.onClick = const (auto e) { openInventory(); }
```

Themes can detect immutability:

```alchemy
typeof(x.onClick).Members["const"] == true
```

---

# **4. NRI: Discovery, Documentation, and Distribution**

## **4.1 What NRI Is**
NRI (Named Resource Identifier) is a universal addressing system:

```
nri://engine/ui/generator
nri://game/ui/theme/schema
nri://mod/awesome_theme
```

## **4.2 What NRI Enables**
- Package manager can fetch modules by NRI  
- Editor can introspect modules by NRI  
- Modders can discover UI schemas  
- Themes can target UI elements  
- Documentation can be auto‑generated  
- LLMs can understand the structure of the engine and game  

## **4.3 Modders Become First‑Class Users**
A modder can inspect:

```
nri://game/ui/theme/schema
```

…and immediately know:
- what UI elements exist  
- what metadata they expose  
- how to write a compatible theme  

Themes can even become **cross‑game** if they follow shared metadata conventions.

---

# **5. Partial Evaluation as a Build System**

## **5.1 Engine Phase**
Engine developers write:
- UI generators  
- theme systems  
- editor tools  
- profiling systems  
- reflection utilities  

These are general and metadata‑heavy.

## **5.2 Game Phase**
Game developers provide:
- concrete data types  
- concrete assets  
- concrete themes  
- concrete UI rules  

The VM partially evaluates engine + game code together.

## **5.3 Runtime Phase**
The VM produces:
- no reflection  
- no UI generation  
- no theme resolution  
- no editor systems  
- no profiler systems  

Only the **specialized runtime** remains.

This is effectively a compiler pipeline, but without a compiler.

---

# **6. Benefits**

## **6.1 For Engine Developers**
- Write systems once  
- Let partial evaluation specialize them  
- No codegen needed  
- No separate reflection system  

## **6.2 For Game Developers**
- UI generated from data  
- Themes override appearance  
- Direct references for performance  
- No boilerplate UI code  

## **6.3 For Modders**
- Same language as engine and game  
- NRI for discovery  
- Themes are portable  
- UI metadata is readable  
- No reverse‑engineering required  

## **6.4 For Runtime Performance**
- No reflection  
- No dynamic UI generation  
- No theme resolution  
- No editor overhead  
- Retained‑mode UI with direct references  

---

# **7. Summary**

Alchemy’s design creates a unified ecosystem where:

- **Types are values**  
- **Metadata is first‑class**  
- **Decorators shape behavior**  
- **Reflection is built‑in**  
- **Evaluation is opportunistic**  
- **UI is generated from data**  
- **Themes override UI safely**  
- **NRI connects engine, game, and mods**  
- **Partial evaluation specializes the engine into the game**  

This results in an engine where:
- developers write expressive, reflective code  
- modders extend the game with the same power  
- runtime is lean and optimized  
- UI is consistent, themeable, and data‑driven  

It’s a rare combination of flexibility, power, and performance.