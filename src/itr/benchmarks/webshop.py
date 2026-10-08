import os, re, time
from urllib.parse import quote
import requests
from bs4 import BeautifulSoup
from bs4.element import Comment
from itr.benchmarks.base import BaseEnv, StepResult

ACTION_TO_TEMPLATE = {"Description": "description_page.html", "Features": "features_page.html",
                      "Reviews": "review_page.html", "Attributes": "attributes_page.html"}


def clean_str(p):
    try:
        return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")
    except Exception:
        return p


def tag_visible(element):
    ignore = {"style", "script", "head", "title", "meta", "[document]"}
    return element.parent.name not in ignore and not isinstance(element, Comment)


class WebShopEnv(BaseEnv):
    name = "webshop"
    step_limit = 15

    def __init__(self, url=None, timeout=60):
        self.url = url or os.environ.get("WEBSHOP_URL", "http://localhost:28300")
        self.timeout = timeout
        self.http = requests.Session()
        self.uid = 0

    def _get(self, url):
        last = None
        for attempt in range(3):
            try:
                r = self.http.get(url, timeout=self.timeout)
                if r.status_code == 200:
                    return r.text
                last = RuntimeError(f"HTTP {r.status_code}")
            except Exception as e:
                last = e
            time.sleep(1 + 2 * attempt)
        raise RuntimeError(f"webshop request failed: {last}")

    def webshop_text(self, session, page_type, query_string="", page_num=1, asin="", options={}, subpage="", **kw):
        W = self.url
        q = quote(str(query_string).replace("/", " "), safe="")
        if page_type == "init":
            url = f"{W}/{session}"
        elif page_type == "search":
            url = f"{W}/search_results/{session}/{q}/{page_num}"
        elif page_type == "item":
            url = f"{W}/item_page/{session}/{asin}/{q}/{page_num}/{quote(str(options), safe='')}"
        elif page_type == "item_sub":
            url = f"{W}/item_sub_page/{session}/{asin}/{q}/{page_num}/{subpage}/{quote(str(options), safe='')}"
        elif page_type == "end":
            url = f"{W}/done/{session}/{asin}/{quote(str(options), safe='')}"
        html = self._get(url)
        soup = BeautifulSoup(html, "html.parser")
        texts = soup.findAll(text=True)
        visible = list(filter(tag_visible, texts))
        observation, option_type, opts, asins, cnt = "", "", {}, [], 0
        clickables = []
        for t in visible:
            if t == "\n":
                continue
            if t.replace("\n", "").replace("\\n", "").replace(" ", "") == "":
                continue
            if t.parent.name == "button":
                processed = f"\n[{t}] "; clickables.append(str(t))
            elif t.parent.name == "label":
                if f"'{t}'" in str(options.values() if isinstance(options, dict) else options):
                    processed = f"[[{t}]]"
                else:
                    processed = f"[{t}]"
                opts[str(t)] = option_type; clickables.append(str(t))
            elif t.parent.get("class") == ["product-link"]:
                processed = f"\n[{t}] "; asins.append(str(t)); clickables.append(str(t))
            else:
                processed = "\n" + str(t) + " "
                if cnt < 2 and page_type != "init":
                    processed = ""
                option_type = str(t)
                cnt += 1
            observation += processed
        info = {"clickables": clickables}
        if opts:
            info["option_types"] = opts
        if asins:
            info["asins"] = asins
        if "Your score (min 0.0, max 1.0)" in visible:
            idx = visible.index("Your score (min 0.0, max 1.0)")
            info["reward"] = float(visible[idx + 1])
            observation = "Your score (min 0.0, max 1.0): " + visible[idx + 1]
        return clean_str(observation).strip(), info

    def reset(self, episode_id):
        idx = int(str(episode_id).split("_")[-1])
        self.uid += 1
        self.session = f"itr{os.getpid()}x{self.uid}x{int(time.time() * 1000) % 10**9}xfixed_{idx}"
        self.state = {"session": self.session, "page_type": "init"}
        obs, info = self.webshop_text(**self.state)
        self.state.update(info)
        goal = obs.split("Instruction:")[-1].split("[Search]")[0].strip() if "Instruction:" in obs else obs
        self.reward = 0.0
        self.done = False
        return dict(goal=goal, obs=obs, task_type="webshop")

    def step(self, action):
        a = action.strip()
        s = self.state
        done, override, invalid = False, None, False
        try:
            if a.startswith("search[") and a.endswith("]"):
                assert s["page_type"] == "init"
                self.state = {"session": self.session, "page_type": "search", "query_string": a[7:-1], "page_num": 1}
            elif a.startswith("click[") and a.endswith("]"):
                b = a[6:-1]
                if b == "Buy Now":
                    assert s["page_type"] == "item"
                    s["page_type"] = "end"; done = True
                elif b == "Back to Search":
                    assert s["page_type"] in ("search", "item_sub", "item")
                    self.state = {"session": self.session, "page_type": "init"}
                elif b == "Next >":
                    assert s["page_type"] == "search"
                    s["page_num"] += 1
                elif b == "< Prev":
                    assert s["page_type"] in ("search", "item_sub", "item")
                    if s["page_type"] == "search":
                        assert s["page_num"] > 1
                        s["page_num"] -= 1
                    elif s["page_type"] == "item_sub":
                        s["page_type"] = "item"
                    elif s["page_type"] == "item":
                        s["page_type"] = "search"; s["options"] = {}
                elif b in ACTION_TO_TEMPLATE:
                    assert s["page_type"] == "item"
                    s["page_type"] = "item_sub"; s["subpage"] = b
                else:
                    if s["page_type"] == "search":
                        assert b in s.get("asins", [])
                        s["page_type"] = "item"; s["asin"] = b
                    elif s["page_type"] == "item":
                        assert "option_types" in s and b in s["option_types"], (b,)
                        ot = s["option_types"][b]
                        s.setdefault("options", {})[ot] = b
                        override = f"You have clicked {b}."
                    else:
                        assert False
            else:
                assert False
        except AssertionError:
            invalid = True
        if invalid:
            obs = "Invalid action!"
            return StepResult(obs=obs, reward=0.0, done=False, score=0.0, success=False, invalid=True, info={})
        keep = {k: v for k, v in self.state.items() if k in ("session", "page_type", "query_string", "page_num", "asin", "options", "subpage")}
        obs, info = self.webshop_text(**keep)
        self.state.update(info)
        if override:
            obs = override
        reward = info.get("reward", 0.0)
        if done:
            self.reward = reward; self.done = True
        return StepResult(obs=obs, reward=float(reward), done=done, score=100.0 * float(reward) if done else 0.0,
                          success=done and reward >= 1.0, invalid=False, info={})

    def admissible_actions(self):
        s = self.state
        if s["page_type"] == "init":
            return ["search[<query>]"]
        out = [f"click[{c}]" for c in s.get("clickables", [])]
        return list(dict.fromkeys(out))

    def ground_truth_facts(self):
        s = self.state
        return dict(page_type=s.get("page_type"), asins=s.get("asins", []), options=s.get("options", {}),
                    asin=s.get("asin"), query=s.get("query_string"))

    def action_type(self, action):
        a = action.strip()
        if a.startswith("search["):
            return "search"
        if a.startswith("click["):
            b = a[6:-1]
            if b == "Buy Now":
                return "buy"
            if b in ("Back to Search", "Next >", "< Prev"):
                return "navigate"
            if b in ACTION_TO_TEMPLATE:
                return "subpage"
            if re.fullmatch(r"[A-Z0-9]{10}", b):
                return "click_item"
            return "click_option"
        return "other"
