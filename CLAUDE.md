# robo_tsa

Neuro-symbolic TSA luggage checker: an LLM turns text into structured facts, clingo (ASP) decides.
Run everything with `uv run` from this folder. `.env` must exist (copy `.env.template`), even for scripts that never call an LLM.

## Choosing the model

`--model qwen-8b | llama-8b | mistral-7b` on `parse_question.py` (aliases in `src/robo_tsa/utils/models.py`, same IDs as multi-agent-qbaf-llm). An alias or full HF ID runs through vLLM at `VLLM_BASE_URL` (default `http://localhost:8000/v1`); a `<provider>/<model>` spec passes through. Without `--model`, `LLM_MODELS` in `.env` is used. Qwen3 thinking is turned off automatically. Cached answers are keyed by model, so models never share cache entries.

## Running the question parser

```bash
uv run python -m robo_tsa.parse_question.parse_question --file test/parse_questions.txt --model qwen-8b
```
`test/parse_questions.txt` is the working set (one question per line, `#` comments, ids p001… in order; add new ones at the end). A `.json` list of `{"id", "question"}` also works. Results (question, scenario, clingo verdicts, warnings, error) go to `artifacts/parse_results_<model>.json`, one file per model.

A single question also works: `... parse_question "Can I bring scissors in my backpack?" --model qwen-8b` prints the scenario JSON and clingo's report, and saves the same results file.

## Where the prompts are

| Pipeline part | File | Prompts |
|---|---|---|
| Step 2: sentences → policy statements | `src/robo_tsa/extract_asp/step2_decompose_sentences.py` | `CLASSIFY_SYSTEM`, `CLASSIFY_HUMAN`, `CLASSIFY_REPAIR` |
| Step 3: statements → JSON rules | `src/robo_tsa/extract_asp/step3_extract_rules.py` | `EXTRACT_SYSTEM`, `EXTRACT_HUMAN`, `EXTRACT_REPAIR` |
| Question parser: question → scenario JSON (in progress) | `src/robo_tsa/parse_question/parse_question.py` | `PARSE_SYSTEM`, `PARSE_HUMAN`, `PARSE_REPAIR` |
| Shared retry text | `src/robo_tsa/extract_asp/extract_common.py` | `REPAIR_SUFFIX` |

Prompt convention: constants at the top of the step file; `*_SYSTEM` ends with `.replace("{", "{{").replace("}", "}}")`; per-call values go in `*_HUMAN` as `{placeholders}`; every call goes through `Step` (cache + JSON + pydantic check + one repair retry).

## Current scope (decided 2026-11-17)

**We only handle items carried as `carry_on` or `checked` luggage.** The other routes listed under "Cases the two modes don't capture" (taken at the gate, the airline decides, not flown) are deferred, to be addressed later. Until then, don't add a third mode or verdict, and don't build prompts, test questions or evaluation around those cases.

## How items can be carried (what the data supports)

The data has exactly **two** modes: `carry_on` and `checked`.
`tsa_all.json` has only those two verdict columns, `BAGS = ("carry_on", "checked")` in `utils/config.py`, and `query.py` rejects any other `bag`.

**`carry_on` = everything that goes through the security checkpoint with the traveler**, including the carry-on bag, personal item, handbag, backpack, pockets, and what they wear or hold.
- "pocket", "handbag" and "purse" appear in none of the 214 sentences; "on their person" appears once (s178, Galaxy Note 7, banned everywhere).
- 30 sentences phrase permission as "allowed through the checkpoint" (e.g. drones s074, flowers s097, safety razor s177); that is the carry-on verdict.

**`checked` = the suitcase handed over at check-in** ("cargo compartment" in s020 means checked).

Each scenario item has its own `bag`, so one traveler can have a phone in a pocket (`carry_on`) and a power bank in the suitcase (`checked`). Per-traveler totals such as `quart_bag_count` go in the `passenger` block, not on an item.

| Item | carry_on | checked |
|---|---|---|
| Cell Phones | Yes | Yes |
| Phone Chargers (power banks) | Yes | **No** |
| Laptops | Yes | Yes |
| Knives | **No** (except rounded/butter knives) | Yes |
| Scissors | Yes, under 4 in from the pivot (r0020) | Yes |

### Cases the two modes don't capture

1. **Through the checkpoint but not into the cabin (taken at the gate):** wheelchairs and mobility devices (s020, stowed in cargo); personal medical oxygen (s150, "into the gate area", not the cabin). As `carry_on` they are judged at the checkpoint only.
2. **The airline decides:** 13 items say "Check with Airline" for carry-on and 12 for checked (bicycles, brass instruments, drones, dry ice, EPIRBs, engine-powered equipment, hoverboards, live lobster, metal detector, microwave, Segways, small pets, solar panels, tent). Step 4 adds bans only for a plain "No", so these come out **allowed** unless an LLM rule applies (dry ice has r0080, r0081).
3. **Not flown:** shipping or leaving it at home is only advice (s048, canned foods).

**Deferred (see Current scope).** Options for later: (a) keep two modes and report these as limitations (least work, matches TSA's columns); (b) add a third mode such as `gate`; (c) add an "airline decides" verdict. (b) and (c) change `utils/config.py`, `encoding.lp` and the parser prompt.

### For the question parser prompt

- `carry_on`: carry-on, backpack, purse, handbag, personal item, pocket, wearing, holding, "on me", "on the plane".
- `checked`: checked bag, suitcase I check, bag handed over at the counter.
- Bag not stated: still open; the scenario format currently requires `bag`.

## MCS example: pepper spray (worked out 2026-11-17; ASP encoding still to do)

MCS = minimal correction set: the smallest set of changes to the traveler's facts that makes every item `allowed`. Changeable: each item's bag, its attribute values (including stating an unknown fact), and whether it is brought ("leave at home"). Fixed: the KB rules. Found by brute-force search checked with clingo: `uv run python scripts/mcs_search.py scenario.json` (experimental, not committed).

Scenario (example 3 in the baseline prompt draft):
```prolog
item(phone_1).        item_in(phone_1,carry_on).        item_type(phone_1,cell_phones).
item(power_bank_1).   item_in(power_bank_1,checked).    item_type(power_bank_1,power_banks).
item(pepper_spray_1). item_in(pepper_spray_1,carry_on). item_type(pepper_spray_1,pepper_spray).
```
Verdicts: phone allowed; power bank forbidden (`tsa_checked_forbid_power_banks`); pepper spray forbidden (`tsa_carry_on_forbid_pepper_spray`). Two conflicts (two MUSs), so every MCS fixes both items:

| MCS | Power bank | Pepper spray |
|---|---|---|
| 1 | move to `carry_on` | leave at home |
| 2 | leave at home | leave at home |
| 3 | move to `carry_on` | move to `checked` + the 4 facts below |
| 4 | leave at home | move to `checked` + the 4 facts below |

Pepper spray in `checked` with no facts is **undetermined**: rules r0064–r0067 each need one fact. With all four it is allowed, so each is needed and MCS 3 and 4 are still minimal:
```prolog
given(pepper_spray_1,container_volume,118000).    % <= 118 ml (4 fl oz)        r0064
given(pepper_spray_1,activation_protected,true).  % safety cap on              r0065
given(pepper_spray_1,tear_gas_pct,2000).          % <= 2% tear gas             r0066
given(pepper_spray_1,quantity,1000).              % one per passenger          r0067
```

Points for the ASP version:
- Counting "state an unknown fact" as a change is what makes MCS 3 and 4 exist; with only given facts changeable, pepper spray can only be left at home.
- "Leave at home" always works; list it separately or drop it so the real fixes stand out.
- Safe values are the rule boundaries (exactly 118 ml, exactly 2%); any value on the safe side works.
- Every MCS hits both MUSs (minimal hitting set duality).

## The 3-1-1 rule (where it lives)

TSA's carry-on liquids rule: containers of **3.4 oz / 100 ml** or less, all in **1** quart-sized bag, **1** bag per passenger. It applies to **carry_on only**; checked bags have no 3-1-1 limit.

**Definition (hand-written, the single source):** `input/tsa_attributes.json:771`, `definitions.liquid_limit_violation`. A violation if ANY of:
- `container_volume > 100 ml` (`tsa_attributes.json:3`)
- `in_quart_bag = false` (`:518`)
- `quart_bag_count > 1`, a passenger-level fact (`:594`), so it goes in the scenario's `passenger` block

**Rules that use it** (all `forbid`, carry_on), 69 item types in total:

| Rule | Items | Extra condition |
|---|---|---|
| r0001 | 56 liquids/gels/aerosols (shampoo, toothpaste, perfume, sunscreen, wine, ...) | none |
| r0002 | 10 medical/baby items (baby formula, breast milk, insulin, contact lens solution, liquid medications, ...) | unless `medical_liquid_exempt` (`tsa_attributes.json:795`: medically necessary AND reasonable quantity) |
| r0003 | freezer packs, ice | unless `physical_state = frozen_solid` |
| r0004 | gel ice packs | unless frozen solid, and unless medically exempt |

**In ASP:** `input/asp/rules.lp:4` (the definition as `nany`/`lcmp` facts, `refroot(liquid_limit_violation,n1)`, line 19), then `rc_ref(r0001,1,liquid_limit_violation,pos)` at line 115 (r0002: 137, r0003: 157). Values are x1000: 100 ml = `100000`, 1 bag = `1000`.

**Source sentences:** s038 (liquid/gel food over 3.4 oz), s111 (gel toys), s112 (glow sticks), s117 (hand sanitizer), s163 (wet food), s192 (snow globes), s100 (partly melted frozen items); exceptions s017 (baby items) and s171 (prescription wet pet food).

**Example:** 200 ml shampoo in carry_on → `violation(r0001,shampoo_1,carry_on)`; fixes: move to checked, or a container of 100 ml or less.

**Known gaps:**
- Step 3's prompt example 4 (`step3_extract_rules.py`, around line 129) uses a ref named `carry_on_liquid_violation`, which doesn't exist; the real name is `liquid_limit_violation`.
- The 3-1-1 exemption for nebulizer liquids (s156) is only an `unmapped` note, not a rule.
