from bs4 import BeautifulSoup
from itr.benchmarks.webshop import WebShopEnv, tag_visible, clean_str


class WebShopHTMLEnv(WebShopEnv):
    def webshop_text(self, session, page_type, query_string="", page_num=1, asin="", options={}, subpage="", **kw):
        obs_text, info = super().webshop_text(session, page_type, query_string, page_num, asin, options, subpage, **kw)
        self.last_text_obs = obs_text
        if obs_text.startswith("Your score (min 0.0, max 1.0)"):
            return obs_text, info
        html = self._last_html
        return clean_str(html).strip(), info

    def _get(self, url):
        html = super()._get(url)
        self._last_html = html
        return html
