#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 JAVA_TOOL_OPTIONS="-Xmx6g"
TAG=${1:-full}; THREADS=${2:-4}
cd $ITR/data/webshop/prep
rm -rf index_$TAG
$ITR/envs/webshop/bin/python -m pyserini.index.lucene --collection JsonCollection --input docs_$TAG --index index_$TAG \
  --generator DefaultLuceneDocumentGenerator --threads $THREADS --storePositions --storeDocvectors --storeRaw
echo "INDEX_EXIT=$?"
