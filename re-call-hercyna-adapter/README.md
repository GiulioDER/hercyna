# Chronological RE-call for Hercyna

This store rebuilds the view from the dated history and request supplied by the kit. It uses Voyage Code 4, rerank-3, case-local Lite calibration, the dated fallback, retained expired approvals, and chronological rendering. It reads no recorded views, case IDs, deciding-fact annotations or scored actions. It uses the query date supplied by Hercyna.

The submitted pack is one finished `hercyna run` of 2026-12-29 with `ChronologicalRECall` from this directory, the RE-call source pin below and hercyna 0.2.1 from PyPI. Voyage and DeepSeek are live services, so provider drift can change a rerun: 15 of the 300 views differed from a run on the same records one day earlier.

## Install

Use Python 3.12 or newer in a virtual environment.

```sh
python -m pip install 'git+https://github.com/GiulioDER/RE-call.git@3d9393cd8c8c36e4c30fe9e515ddcbd37c2b5415' 'hercyna==0.2.1' 'voyageai==0.5.0'
```

Install hercyna from PyPI. On Windows, a git checkout with `core.autocrlf` on changes the line endings of `facts_v3.json` and `floor_v3.json`, and `hercyna verify` then refuses the pack at the plan step.

Set `VOYAGE_API_KEY` and `OPENROUTER_API_KEY` in the shell using your own keys. Point `HERCYNA_RECALL_CACHE` at a writable SQLite cache path. A new path works and makes paid Voyage embedding calls. The store uses live Voyage reranking on each case. The config in this directory uses the same DeepSeek model, prompt version and 2,048-token output cap as the submitted run.

## Rerun a maintainer draw

Run these commands from this directory. Use the actual five-file pack folder in place of `PACK_FOLDER`. Set the model-call cap for your account.

```sh
export HERCYNA_RECALL_CACHE="$PWD/voyage-code4.sqlite"
hercyna maintain draw PACK_FOLDER --out draw.json
hercyna run re_call_hercyna.py --decider deepseek.json --own-floor --cases draw.json --out rerun --parallel 1 --cap 2
hercyna maintain reproduce PACK_FOLDER --run rerun --draw draw.json --out reproduction.json
```

The kit records matching views, deciding facts and actions. Maintainers can grant the reproduction after reviewing those results. [Hercyna maintainer procedure](https://github.com/hercyna/hercyna/blob/main/docs/submission.md#74-maintainer-reproduced)
