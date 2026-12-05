# Offline Q&A Assistant: Local LLM Benchmark with Ollama
 
An offline question-answering assistant that answers **only from a supplied article**, using small local LLMs through [Ollama](https://ollama.com). It forces structured JSON output, validates it with Pydantic, retries on bad output, and benchmarks three models on **accuracy, answer quality, speed, RAM and disk**.
 
Everything runs locally on a CPU-only laptop. No internet is needed once the models are downloaded.
 
![Offline test](docs/offline_test.png)
*Airplane mode on, assistant answering from the article.*
 
## Key findings
 
- **llama3.2:3b** was the most accurate model in the final configuration (100%, quality 4.8/5) with fast answers (7.4 s/question).
- **qwen2.5:3b** uses the least RAM (2.17 GB) and is just as fast, but scored 80% in the final configuration.
- **phi3:mini** needs the most RAM (3.87 GB) and is about twice as slow (15.8 s/question).
- **The best model depended on the prompt.** With the original prompt qwen2.5:3b scored 100% and llama3.2:3b 90%. After I changed the prompt wording and added stricter output checks, the ranking flipped. See [Prompt sensitivity](#prompt-sensitivity).
- No model fell for either trap question (asking for facts the article does not contain).
 
## How it works
 
1. The article (`data/article.txt`) and the question go to the model in a single prompt.
2. `ollama.chat(format=...)` forces output matching a JSON schema (`schemas.py`): `answer`, `found_in_article`, `confidence`, `supporting_quote`.
3. Pydantic validates the JSON.
4. `check_rules` in `assistant.py` adds checks a schema cannot express:
   - if `found_in_article` is false, `answer` must be exactly `NOT_FOUND`
   - `supporting_quote` must appear verbatim in the article
   - the answer must not be a sentence fragment or a bare number without a unit
5. If any check fails, the bad output and the error message go back to the model for up to 3 attempts.
 
## Setup (Windows, Git Bash)
 
```bash
# 1. Install Ollama, then pull the models
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull phi3:mini
 
# 2. Create the virtual environment
python -m venv venv
source venv/Scripts/activate      # Command Prompt: venv\Scripts\activate
pip install -r requirements.txt
```
 
Tested with Python 3.11, `ollama` 0.6.4, `pydantic` 2.14.4, `psutil` 7.2.2 and Ollama 0.40.19.
 
## Run
 
Start the Ollama server (see Troubleshooting if `ollama list` is empty), then:
 
```bash
python assistant.py     # 3 demo questions with the retry loop
python benchmark.py     # full benchmark, about 10 to 15 minutes
```
 
Results are written to `results/` (`answers.csv`, `summary.json`, `summary.md`). Earlier runs are kept in `runs/`.
 
For clean timings, plug in the laptop, set Windows to Best performance and close heavy apps before benchmarking.
 
## Benchmark setup
 
- **Article:** a fictional "Brewnest Coffee Co." policy article.
- **Questions (10):** 5 facts, 3 reasoning (arithmetic across several facts), 2 unanswerable traps.
- **Accuracy:** keyword match against the expected answer (`|` means either word; every keyword group must match). A trap question counts as correct only if the answer is `NOT_FOUND` and `found_in_article` is false.
- **Quality (1 to 5, scored by hand):** 5 correct and concise, 4 correct but wordy, 3 correct but sloppy, 2 partly wrong, 1 wrong.
- **RAM:** as reported by Ollama for the loaded model, including context. This is not the Task Manager number.
- **Temperature:** 0. **Hardware:** Windows 11, CPU only, about 7.3 GB RAM.
 
## Results (final configuration)
 
| Model | Accuracy | Quality (1-5) | Valid 1st try | Avg attempts | Failed traps | Avg sec/question | Tokens/sec | Load sec | RAM GB | Disk GB |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2:3b | 100% | 4.8 | 100% | 1.0 | 0 of 2 | 7.4 | 9.5 | 9.1 | 2.57 | 2.02 |
| qwen2.5:3b | 80% | 4.3 | 100% | 1.0 | 0 of 2 | 7.7 | 9.8 | 6.2 | 2.17 | 1.93 |
| phi3:mini | 90% | 4.6 | 90% | 1.1 | 0 of 2 | 15.8 | 7.3 | 6.9 | 3.87 | 2.18 |
 
"Valid 1st try" means the output passed the schema and every rule check on the first attempt. It does not only mean well-formed JSON.
 
**Wrong answers (final run):**
 
- llama3.2:3b: none.
- qwen2.5:3b: Q6 gave Rs. 930 instead of Rs. 960; Q7 said "20 Brew Points" instead of 200.
- phi3:mini: Q6 gave Rs. 1,010 instead of Rs. 960. Q2 needed one retry.
 
## Prompt sensitivity
 
I ran the benchmark three times to see how much the prompt and output rules matter.
 
| Run | What changed | Accuracy (llama / qwen / phi3) | Avg sec/question | Tokens/sec |
|---|---|---|---|---|
| v1 | Original prompt, schema, two rules | 90% / 100% / 90% | 6.2 / 8.2 / 15.1 | 9.2 / 9.6 / 7.3 |
| v2 (arith) | Added answer-style lines, schema field descriptions, fragment and bare-number rules, and a "check the arithmetic" line | 100% / 80% / 90% | 10.9 / 10.3 / 23.7 | 6.8 / 7.4 / 4.8 |
| v2 (no arith) | Same as v2 without the arithmetic line (final) | 100% / 80% / 90% | 7.4 / 7.7 / 15.8 | 9.5 / 9.8 / 7.3 |
 
- The style rules did what they were meant to: answers now carry units, and fragments such as "But within 14 days of delivery" are rejected and retried.
- The "check the arithmetic" line made no measurable difference, so it was dropped. The option is still available with `PROMPT_VARIANT=arith`.
- qwen2.5:3b got the same two reasoning questions wrong in both v2 runs. At temperature 0 this is repeatable, so it is a real effect of the v2 changes and not random noise. I have not isolated which change caused it.
- The v2 (arith) timings are slower for all three models, which points to background load on the laptop during that run, not to the prompt. The v2 (no arith) run was repeated under clean conditions and matches v1 speeds.
 
## Recommendation
 
- **Default: llama3.2:3b.** Best accuracy and quality in the final configuration, fast, and a moderate 2.57 GB of RAM.
- **If RAM is tight: qwen2.5:3b.** Lowest memory and equally fast, but check it on your own questions, since its accuracy changed with the prompt.
- **phi3:mini only if RAM and latency are not limits.** It is the slowest and heaviest, and the only model that needed a retry.
 
## Caveats
 
- Only 10 questions, so one answer is worth 10 percentage points. Differences of one question are weak evidence.
- Quality scores are manual. v1 was not scored on the final rubric, so quality is reported only for the final run.
- The prompt was tuned using these same 10 questions, so the v2 accuracy may be optimistic. A larger held-out question set is the next step.
- Everything ran on CPU, so speed and memory will differ on other hardware.
- Load time varied noticeably between runs (for llama3.2:3b from 4.8 s to 10.3 s), so treat it as approximate.
 
## Troubleshooting
 
- **`ollama list` is empty, or a model starts downloading again.** The Ollama tray app can start a server that ignores `OLLAMA_MODELS` and reads an empty default folder. Fix: stop the Ollama processes, set `OLLAMA_MODELS` to your models folder, then run `ollama serve` once and leave that window open. Do not start two servers.
- **The classic Command Prompt freezes when clicked.** QuickEdit mode paused it. Press Esc, or turn QuickEdit off in the window properties.
 
## Project structure
 
```
data/article.txt, data/questions.json   article and 10 questions
schemas.py                              Pydantic model AssistantAnswer
assistant.py                            prompt, rule checks, retry loop, demo
benchmark.py                            runs all questions on each model
test_schema.py                          schema tests
results/                                latest run
runs/                                   v1, v2_arith, v2_noarith
docs/offline_test.jpeg                 offline demo screenshot
requirements.txt
```
