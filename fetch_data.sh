#!/bin/bash
# Downloads the public datasets at fixed revisions into data/raw (git-ignored). About 6 GB.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/raw; cd data/raw
get() { # repo revision path name
  [ -s "$4" ] || { curl -fsSL --retry 3 "https://huggingface.co/datasets/$1/resolve/$2/$3" -o "$4.part" && mv "$4.part" "$4"; }
}
get yixuantt/MultiHopRAG 71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82 MultiHopRAG.json news_questions.json
get yixuantt/MultiHopRAG 71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82 corpus.json news_corpus.json
for s in train dev test; do get RegNLP/ObliQA 53d87b5b72f9450c56e90cbde216885c8021dbf7 ObliQA/ObliQA_$s.json obliqa_$s.json; done
# Training questions only. One of the two files is enough, 166 MB.
get hotpotqa/hotpot_qa 1908d6afbbead072334abe2965f91bd2709910ab distractor/train-00000-of-00002.parquet hotpot_train.parquet
get dgslibisey/MuSiQue c8f4f8c9465fb69d31a8eae894c3fd509c4ca321 musique_ans_v1.0_train.jsonl musique_train.jsonl
for r in browsecomp-plus:144cff8e35b5eaef7e526346aa60774a9deb941f browsecomp-plus-corpus:b27b02bc3e45511b8b82a13e6f90ce761df726f6; do
  repo=${r%%:*}; rev=${r##*:}
  curl -fsSL "https://huggingface.co/api/datasets/Tevatron/$repo/tree/$rev?recursive=true" | grep -oE '"path":"[^"]+\.parquet"' | cut -d'"' -f4 | { while read -r f; do
    get "Tevatron/$repo" "$rev" "$f" "$repo-$(basename "$f")" & done; wait; }
done
# Published Qwen3-Embedding-8B vectors of the research documents, 1.6 GB. data.py reads them without running pickle code.
for i in 1 2 3 4; do get Tevatron/browsecomp-plus-indexes b3f37f70c33829eb09d04784a54277a31871fd63 "qwen3-embedding-8b/corpus.shard${i}_of_4.pkl" "vectors-$i.pkl" & done; wait
