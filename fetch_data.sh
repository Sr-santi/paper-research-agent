#!/bin/bash
# Downloads the public datasets at fixed revisions into data/raw (git-ignored). About 1.8 GB.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/raw; cd data/raw
get() { # repo revision path name
  [ -s "$4" ] || { curl -fsSL --retry 3 "https://huggingface.co/datasets/$1/resolve/$2/$3" -o "$4.part" && mv "$4.part" "$4"; }
}
get yixuantt/MultiHopRAG 71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82 MultiHopRAG.json news_questions.json
get yixuantt/MultiHopRAG 71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82 corpus.json news_corpus.json
for s in train dev test; do get RegNLP/ObliQA 53d87b5b72f9450c56e90cbde216885c8021dbf7 ObliQA/ObliQA_$s.json obliqa_$s.json; done
for r in browsecomp-plus:144cff8e35b5eaef7e526346aa60774a9deb941f browsecomp-plus-corpus:b27b02bc3e45511b8b82a13e6f90ce761df726f6; do
  repo=${r%%:*}; rev=${r##*:}
  curl -fsSL "https://huggingface.co/api/datasets/Tevatron/$repo/tree/$rev?recursive=true" | grep -oE '"path":"[^"]+\.parquet"' | cut -d'"' -f4 | { while read -r f; do
    get "Tevatron/$repo" "$rev" "$f" "$repo-$(basename "$f")" & done; wait; }
done
ls -la
