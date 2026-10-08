import argparse, json, os, sqlite3, sys, threading
from collections import OrderedDict

ITR = os.environ["ITR"]
WS = os.path.join(ITR, "data/webshop/WebShop")
sys.path.insert(0, WS)
os.chdir(WS)


class LazyProducts:
    def __init__(self, path, cap=20000):
        self.path, self.cap = path, cap
        self.local = threading.local()
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        db = sqlite3.connect(path)
        self.n = db.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        db.close()

    def _db(self):
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        return self.local.db

    def __contains__(self, asin):
        with self.lock:
            if asin in self.cache:
                return True
        return self._db().execute("SELECT 1 FROM products WHERE asin=?", (asin,)).fetchone() is not None

    def __getitem__(self, asin):
        with self.lock:
            if asin in self.cache:
                self.cache.move_to_end(asin)
                return self.cache[asin]
        row = self._db().execute("SELECT j FROM products WHERE asin=?", (asin,)).fetchone()
        if row is None:
            raise KeyError(asin)
        p = json.loads(row[0])
        with self.lock:
            self.cache[asin] = p
            if len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        return p

    def __len__(self):
        return self.n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=28300)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    prep = os.path.join(ITR, "data/webshop/prep")
    if a.tag == "small":
        os.environ["WEBSHOP_SMALL"] = "1"
    import web_agent_site.app as wapp
    import web_agent_site.engine.engine as eng
    from pyserini.search.lucene import LuceneSearcher
    wapp.product_item_dict = LazyProducts(os.path.join(prep, f"products_{a.tag}.sqlite"))
    wapp.product_prices = json.load(open(os.path.join(prep, f"prices_{a.tag}.json")))
    wapp.goals = json.load(open(os.path.join(prep, f"goals_{a.tag}.json")))
    wapp.weights = [g['weight'] for g in wapp.goals]
    wapp.attribute_to_asins = {}
    wapp.all_products = []
    wapp.search_engine = LuceneSearcher(os.path.join(prep, f"index_{a.tag}"))
    orig = eng.get_top_n_product_from_keywords

    def safe_top_n(keywords, search_engine, all_products, product_item_dict, attribute_to_asins=None):
        if keywords and keywords[0] in ('<r>', '<a>', '<c>', '<q>'):
            keywords = keywords[1:] or ['']
        return orig(keywords, search_engine, all_products, product_item_dict, attribute_to_asins)
    wapp.get_top_n_product_from_keywords = safe_top_n
    wapp.print = lambda *a, **k: None
    print(f"webshop ready: {len(wapp.product_item_dict)} products, {len(wapp.goals)} goals, port {a.port}", flush=True)
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    wapp.app.run(host="0.0.0.0", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
