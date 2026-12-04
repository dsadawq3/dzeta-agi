# DZETA CPU/GPU model parity

- binary: `C:\Users\PC MOD\Projects\dzeta-agi-rs\target\release\dzeta.exe`
- models dir: `C:\Users\PC MOD\Desktop\dzeta_work\dzeta-agi\benchmarks\models`
- matrix: 4 prompts x 2 lengths x 2 temperatures = 16 runs per model
- gpu feature compiled in: true
- gpu half: executed (DZETA_GPU=1)
- thresholds: greedy runs exact, sampled runs >= 90% token match
- verdict: **FAIL**

## dzeta_tinystories_v3.dzeta.bin

greedy: 5/8 exact, sampled: 6/8 >= 90%, worst first divergence: index 39 ("the little robot", n=40, T=0.30)

| prompt | tokens | temp | result | match | first diff | cpu | gpu |
|---|---|---|---|---|---|---|---|
| the little robot | 8 | 0.00 | exact | 100.0% | none | set looked at school learn secret No don't | set looked at school learn secret No don't |
| the little robot | 8 | 0.30 | exact | 100.0% | none | set looked at school Look after few pages | set looked at school Look after few pages |
| the little robot | 40 | 0.00 | exact | 100.0% | none | set looked at school learn secret No don't worry mother We fix Her . mom so she could swim... | set looked at school learn secret No don't worry mother We fix Her . mom so she could swim... |
| the little robot | 40 | 0.30 | diff | 97.5% | 39: "." vs "!" | set looked at school Look after few pages kind who helped everyone joined even used basket... | set looked at school Look after few pages kind who helped everyone joined even used basket... |
| red apple | 8 | 0.00 | exact | 100.0% | none | which means " , . nobody power teacher | which means " , . nobody power teacher |
| red apple | 8 | 0.30 | exact | 100.0% | none | which means " , nobody power teacher taught | which means " , nobody power teacher taught |
| red apple | 40 | 0.00 | diff | 90.0% | 33: "." vs "!" | which means " , . nobody power teacher taught village mayor " , . ! " desk , . " ! , . " s... | which means " , . nobody power teacher taught village mayor " , . ! " desk , . " ! , . " s... |
| red apple | 40 | 0.30 | diff | 87.5% | 31: "\"" vs "!" | which means " , nobody power teacher taught . signs village " mayor , . ! " , . ! " , . sp... | which means " , nobody power teacher taught . signs village " mayor , . ! " , . ! " , . sp... |
| blue ocean waves | 8 | 0.00 | exact | 100.0% | none | rock wished complained " , . ! " | rock wished complained " , . ! " |
| blue ocean waves | 8 | 0.30 | exact | 100.0% | none | rock wished complained " . , ! " | rock wished complained " . , ! " |
| blue ocean waves | 40 | 0.00 | diff | 90.0% | 26: "!" vs "wished" | rock wished complained " , . ! " , . mysterious gift smile its face back let push waves ro... | rock wished complained " , . ! " , . mysterious gift smile its face back let push waves ro... |
| blue ocean waves | 40 | 0.30 | exact | 100.0% | none | rock wished complained " . , ! " . mysterious gift its face back let push waves rock zippe... | rock wished complained " . , ! " . mysterious gift its face back let push waves rock zippe... |
| if count | 8 | 0.00 | exact | 100.0% | none | swim depths ocean " , . cave ! | swim depths ocean " , . cave ! |
| if count | 8 | 0.30 | exact | 100.0% | none | swim depths ocean " . , cave ! | swim depths ocean " . , cave ! |
| if count | 40 | 0.00 | diff | 57.5% | 12: "," vs "!" | swim depths ocean " , . cave ! " , . " , ! . " , . ocean " , ! . " , . " ! , . " , . ! " ,... | swim depths ocean " , . cave ! " , . " ! , . " , ! . " , ocean . " , ! . " , . ! " , . " !... |
| if count | 40 | 0.30 | diff | 42.5% | 11: "!" vs "ready" | swim depths ocean " . , cave ! " , . ! - " . , " ! . " , ocean . " , ! " . , " . ! , " . ,... | swim depths ocean " . , cave ! " , . ready pool secret , " . sword ! " , . " Ted proudly ,... |
