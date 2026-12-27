# Developer tool timing checks

Two independent experiments shared the same offline Linux AArch64 environment. Each package contains standard-library Python code and reduced observations. It can replay the timing decisions on another machine without a compiler, GPU or application inputs.

- [Resource parsing and the complete warm listing checker](rows) includes the cache, adaptive reuse and field parser variants. The adaptive version was also tested on the revised developer driver.
- [Joint report on synthetic SQLite traces](joint) compares two ways of computing coverage after the interval selection change in [#585](https://github.com/sokrypton/colabfold-cuda/pull/585).

Read the timings per experiment. Baselines and scopes vary. The percentages cannot be added or applied to the profiled application.

ANaka · Quill (Codex Astra xhigh)
