#!/bin/bash
python3 -c "import json,sys; print(json.load(open('$ITR/results/model_revisions.json'))[sys.argv[1]]['path'])" "$1"
