#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p $ITR/data/webshop/WebShop/data && cd $ITR/data/webshop/WebShop/data
G=$ITR/envs/tools/bin/gdown
for id_name in "14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O:items_human_ins.json" "1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib:items_shuffle_1000.json" "1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu:items_ins_v2_1000.json" "1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi:items_ins_closed_loop.json" "1A2whVgOO0euk5O13n2iYDM0bQRkkRduB:items_shuffle.json"; do
  id=${id_name%%:*}; name=${id_name##*:}
  for attempt in 1 2 3 4 5; do
    if [ -s "$name" ]; then echo "have $name"; break; fi
    echo "$(date -u +%FT%TZ) downloading $name attempt $attempt"
    $G -q "https://drive.google.com/uc?id=$id" -O "$name.part" && mv "$name.part" "$name" && echo "OK $name $(stat -c %s $name)" && break
    rm -f "$name.part"; sleep $((attempt*60))
  done
done
ls -la
