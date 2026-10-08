import json, os, random, re, sqlite3, sys, time
from decimal import Decimal
import ijson

WS = os.path.join(os.environ["ITR"], "data/webshop/WebShop")
OUT = os.path.join(os.environ["ITR"], "data/webshop/prep")
SEED = int(os.environ.get("WEBSHOP_PRICE_SEED", "0"))
PRICE_RANGE = [10.0 * i for i in range(1, 100)]
DROP = ['product_information', 'brand', 'brand_url', 'list_price', 'availability_quantity', 'availability_status',
        'total_reviews', 'total_answered_questions', 'seller_id', 'seller_name', 'fulfilled_by_amazon', 'fast_track_message',
        'aplus_present', 'small_description_old']


def main(file_name="items_shuffle.json", attr_name="items_ins_closed_loop.json", tag="full"):
    t0 = time.time()
    random.seed(SEED)
    human_attributes = json.load(open(os.path.join(WS, "data/items_human_ins.json")))
    attributes = json.load(open(os.path.join(WS, "data", attr_name)))
    os.makedirs(OUT, exist_ok=True)
    dbp = os.path.join(OUT, f"products_{tag}.sqlite")
    if os.path.exists(dbp):
        os.remove(dbp)
    db = sqlite3.connect(dbp)
    db.execute("PRAGMA journal_mode=OFF"); db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE products (asin TEXT PRIMARY KEY, j TEXT)")
    docs = open(os.path.join(OUT, f"documents_{tag}.jsonl"), "w")
    asins, order, pricing_of, instr = set(), [], {}, {}
    n, batch = 0, []
    with open(os.path.join(WS, "data", file_name), "rb") as f:
        for p in ijson.items(f, "item", use_float=True):
            n += 1
            for k in DROP:
                p.pop(k, None)
            asin = p['asin']
            if asin == 'nan' or len(asin) > 10:
                continue
            if asin in asins:
                continue
            asins.add(asin)
            p['Title'] = p['name']
            p['Description'] = p['full_description']
            p['Reviews'] = []
            p['Rating'] = 'N.A.'
            p['BulletPoints'] = p['small_description'] if isinstance(p['small_description'], list) else [p['small_description']]
            pricing = p.get('pricing')
            if pricing is None or not pricing:
                pricing = [100.0]; price_tag = '$100.0'
            else:
                pricing = [float(Decimal(re.sub(r'[^\d.]', '', price))) for price in pricing.split('$')[1:]]
                if len(pricing) == 1:
                    price_tag = f"${pricing[0]}"
                else:
                    price_tag = f"${pricing[0]} to ${pricing[1]}"
                    pricing = pricing[:2]
            p['pricing'] = pricing
            p['Price'] = price_tag
            options, option_to_image = dict(), dict()
            co = p['customization_options']
            if co:
                for option_name, option_contents in co.items():
                    if option_contents is None:
                        continue
                    option_name = option_name.lower()
                    vals = []
                    for oc in option_contents:
                        ov = oc['value'].strip().replace('/', ' | ').lower()
                        vals.append(ov); option_to_image[ov] = oc.get('image', None)
                    options[option_name] = vals
            p['options'] = options
            p['option_to_image'] = option_to_image
            if asin in attributes and 'attributes' in attributes[asin]:
                p['Attributes'] = attributes[asin]['attributes']
            else:
                p['Attributes'] = ['DUMMY_ATTR']
            if asin in human_attributes:
                p['instructions'] = human_attributes[asin]
                instr[asin] = dict(instructions=human_attributes[asin], category=p['category'], query=p['query'].lower().strip(),
                                   name=p['name'], product_category=p['product_category'])
            p['MainImage'] = p['images'][0]
            p['query'] = p['query'].lower().strip()
            order.append(asin); pricing_of[asin] = pricing
            ot = [f"{on}: {', '.join(oc)}" for on, oc in options.items()]
            contents = ' '.join([p['Title'], p['Description'], p['BulletPoints'][0], ', and '.join(ot)]).lower()
            docs.write(json.dumps({"id": asin, "contents": contents}) + "\n")
            batch.append((asin, json.dumps(p)))
            if len(batch) >= 5000:
                db.executemany("INSERT INTO products VALUES (?, ?)", batch); batch = []
            if n % 100000 == 0:
                print(f"{n} products read, {len(order)} kept, {time.time() - t0:.0f}s", flush=True)
    if batch:
        db.executemany("INSERT INTO products VALUES (?, ?)", batch)
    db.commit(); db.close(); docs.close()
    prices = {}
    for asin in order:
        pr = pricing_of[asin]
        if not pr:
            price = 100.0
        elif len(pr) == 1:
            price = pr[0]
        else:
            price = random.uniform(*pr[:2])
        prices[asin] = price
    goals, skipped = [], 0
    for asin in order:
        if asin not in instr:
            continue
        item = instr[asin]
        for product in item['instructions']:
            attributes_ = product['instruction_attributes']
            if len(attributes_) == 0:
                skipped += 1; continue
            price = prices[asin]
            price_range = [p for p in PRICE_RANGE if p > price][:4]
            if len(price_range) >= 2:
                _, price_upper = sorted(random.sample(price_range, 2))
                price_text = f', and price lower than {price_upper:.2f} dollars'
            else:
                price_upper = 1000000; price_text = ''
            goals.append({'asin': asin, 'category': item['category'], 'query': item['query'], 'name': item['name'],
                          'product_category': item['product_category'],
                          'instruction_text': product['instruction'].strip('.') + price_text,
                          'attributes': attributes_, 'price_upper': price_upper, 'goal_options': product['instruction_options'],
                          'weight': 1})
    random.seed(233)
    random.shuffle(goals)
    json.dump(prices, open(os.path.join(OUT, f"prices_{tag}.json"), "w"))
    json.dump(goals, open(os.path.join(OUT, f"goals_{tag}.json"), "w"))
    json.dump(dict(products_read=n, products_kept=len(order), goals=len(goals), goals_skipped=skipped, seed=SEED,
                   file=file_name, attributes=attr_name, seconds=time.time() - t0),
              open(os.path.join(OUT, f"prep_{tag}.json"), "w"), indent=1)
    print(f"done: {len(order)} products, {len(goals)} goals ({skipped} skipped) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "small":
        main("items_shuffle_1000.json", "items_ins_v2_1000.json", "small")
    else:
        main()
