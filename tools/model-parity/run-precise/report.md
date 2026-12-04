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

## dzeta_mbpp_code_v3.dzeta.bin

greedy: 3/8 exact, sampled: 5/8 >= 90%, worst first divergence: index 23 ("the little robot", n=40, T=0.00)

| prompt | tokens | temp | result | match | first diff | cpu | gpu |
|---|---|---|---|---|---|---|---|
| the little robot | 8 | 0.00 | exact | 100.0% | none | lazy dog find_literals str len < != currlen | lazy dog find_literals str len < != currlen |
| the little robot | 8 | 0.30 | exact | 100.0% | none | lazy dog h_age d_age exit = ) , | lazy dog h_age d_age exit = ) , |
| the little robot | 40 | 0.00 | diff | 95.0% | 23: "[" vs "]" | lazy dog find_literals str len < != currlen maxlen st col_ed current max_sum tri MSIBS gri... | lazy dog find_literals str len < != currlen maxlen st col_ed current max_sum tri MSIBS gri... |
| the little robot | 40 | 0.30 | diff | 62.5% | 18: "=" vs "*" | lazy dog h_age d_age exit = ) , [ ] : ( - + d_age h_age exit ' = . ) , [ ] : d_age h_age e... | lazy dog h_age d_age exit = ) , [ ] : ( - + d_age h_age exit ' * . = ) , [ ] d_age h_age e... |
| red apple | 8 | 0.00 | exact | 100.0% | none | [ , ] = ) : ( + | [ , ] = ) : ( + |
| red apple | 8 | 0.30 | exact | 100.0% | none | [ , ) = ( : ] + | [ , ) = ( : ] + |
| red apple | 40 | 0.00 | diff | 67.5% | 23: "," vs "'" | [ , ] = ) : ( + - ' . * == [ , ] = ) : ( + - [ , ' ] ) : = ( . " [ + , - ] ) = : | [ , ] = ) : ( + - ' . * == [ , ] = ) : ( + - [ ' , ] . = ) : ( + [ - , ] = ' ) : |
| red apple | 40 | 0.30 | diff | 65.0% | 23: "," vs "'" | [ , ) = ( : ] + - ' . * [ == , ) = ( ] : + - [ , ' ) . ] = : ( " [ + , ) - ] = : | [ , ) = ( : ] + - ' . * [ == , ) = ( ] : + - [ ' , ) . = ( ] : [ + - , " ) = ( ' |
| blue ocean waves | 8 | 0.00 | diff | 75.0% | 4: ":" vs ")" | [ , = ] : ) ( + | [ , = ] ) : ( + |
| blue ocean waves | 8 | 0.30 | exact | 100.0% | none | [ , ) = ] : ( + | [ , ) = ] : ( + |
| blue ocean waves | 40 | 0.00 | diff | 57.5% | 4: ":" vs ")" | [ , = ] : ) ( + - ' . * == [ , = ] : ) ( + - [ , ' = . ) ] : ( " [ + , - = ) ] : | [ , = ] ) : ( + - ' . * [ == , = ] ) : ( + - [ ' , = . ] ) : ( [ + - , = ' ] ) : |
| blue ocean waves | 40 | 0.30 | diff | 75.0% | 23: "," vs "'" | [ , ) = ] : ( + - ' . * [ == , ) = ] ( : + - [ , ' ) . ( = ] : [ + , - ( ) = ] : | [ , ) = ] : ( + - ' . * [ == , ) = ] ( : + - [ ' , ) . = ] ( : [ + - , " ) = ' ] |
| if count | 8 | 0.00 | exact | 100.0% | none | * += \| * ord += \| += | * += \| * ord += \| += |
| if count | 8 | 0.30 | exact | 100.0% | none | * += ord += \| += * += | * += ord += \| += * += |
| if count | 40 | 0.00 | diff | 67.5% | 17: "*" vs "<" | * += \| * ord += \| += * += \| * += \| += * \| * += \| += * += \| * += \| += * \| * += \| += * += \| ... | * += \| * ord += \| += * += \| * += \| += * \| < += \| * += * \| += * \| < += \| * += \| * += * \| +=... |
| if count | 40 | 0.30 | diff | 95.0% | 23: "*" vs "\|" | * += ord += \| += * += \| * += \| repititions count * ord += * += \| += * += * \| += remove_dir... | * += ord += \| += * += \| * += \| repititions count * ord += * += \| += * += \| * += remove_dir... |
