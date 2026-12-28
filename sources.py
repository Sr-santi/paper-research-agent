"""Live sources: arXiv, GitHub and SEC company filings. Every text that is read becomes a document, so quotes are checked as in the collections."""
import asyncio, hashlib, html, json, os, re, time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx2 as httpx
from dotenv import dotenv_values

from search import passage

ROOT = Path(__file__).parent
HOSTS = {"export.arxiv.org", "arxiv.org", "ar5iv.labs.arxiv.org", "api.github.com", "raw.githubusercontent.com", "www.sec.gov", "data.sec.gov"}  # nothing else can be read
CODE = (".py", ".md", ".sh", ".yaml", ".yml", ".toml", ".txt", ".json", ".ipynb", ".rs", ".js", ".ts", ".cpp", ".c")
LIMIT = 8_000_000  # bytes of one page
_last, _locks = {}, {}


def client_name(host):
    """A generic name. Only sec.gov also gets the contact that the person wrote in SEC_CONTACT, because the SEC asks for one."""
    if not host.endswith("sec.gov"): return "research-client/1.0"
    contact = os.environ.get("SEC_CONTACT") or dotenv_values(ROOT / ".env").get("SEC_CONTACT")
    if not contact: raise ValueError("company filings need SEC_CONTACT in .env: the SEC asks for a contact")
    return f"research-client/1.0 {contact}"


async def fetch(url):
    """One page as text, only from the hosts above. Saved on disk, so a repeated run reads the same version."""
    allowed = lambda u: urlsplit(u).scheme == "https" and urlsplit(u).hostname in HOSTS
    if not allowed(url): raise ValueError(f"not an allowed source: {urlsplit(url).hostname}")
    host = urlsplit(url).hostname; path = ROOT / "runs" / "sources" / hashlib.sha256(url.encode()).hexdigest()
    if path.exists(): return path.read_text()
    async with _locks.setdefault(host, asyncio.Lock()):  # one request at a time per host, with the pause each one asks for
        await asyncio.sleep(max(0, _last.get(host, 0) + (3 if host == "export.arxiv.org" else .2) - time.time()))
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as c:
            r = await c.get(url, headers={"User-Agent": client_name(host)})
            for _ in range(3):
                if r.status_code not in (301, 302, 307, 308): break
                to = str(r.url.join(r.headers["location"]))
                if not allowed(to): raise ValueError("the page moved to a source that is not allowed")
                r = await c.get(to, headers={"User-Agent": client_name(urlsplit(to).hostname)})
        _last[host] = time.time()
    if r.status_code != 200: raise ValueError(f"{host} answered {r.status_code}")
    if len(r.content) > LIMIT: raise ValueError("the page is too big")
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(r.text); return r.text


class _Text(HTMLParser):
    """The text of a page. A formula is kept as its LaTeX, a heading starts with #."""
    SKIP = {"script", "style", "nav", "footer", "math", "button", "head", "ix:header"}
    def __init__(self): super().__init__(); self.out, self.skip = [], []
    def handle_starttag(self, tag, attrs):
        if tag == "math" and not self.skip: self.out.append(f" ${dict(attrs).get('alttext', '')}$ ")
        if tag in self.SKIP: self.skip.append(tag)
        elif not self.skip: self.out.append("\n\n" + "#" * int(tag[1]) + " " if re.fullmatch("h[1-6]", tag) else "\n" if tag in ("p", "div", "tr", "li", "br", "section", "table") else " | " if tag in ("td", "th") else "")
    def handle_endtag(self, tag):
        if self.skip and tag == self.skip[-1]: self.skip.pop()
        elif re.fullmatch("h[1-6]", tag) and not self.skip: self.out.append("\n")
    def handle_data(self, s):
        if not self.skip: self.out.append(re.sub(r"\s+", " ", s))


def text_of(page):
    p = _Text(); p.feed(page); t = re.sub(r"[ \xa0]+", " ", "".join(p.out))
    return re.sub(r"\s*\n\s*\n\s*", "\n\n", re.sub(r"(\| *){2,}", "| ", t)).strip()


def arxiv_id(s): m = re.search(r"\b(\d{4}\.\d{4,5})(v\d+)?\b", s); return m[1] if m else None
def field(entry, tag): return " ".join(html.unescape((re.findall(rf"<{tag}>(.*?)</{tag}>", entry, re.S) or [""])[0]).split())
def entries(feed): return re.findall(r"<entry>(.*?)</entry>", feed, re.S)


class Library:
    """The documents that one run has read, with the same `get` as a collection."""
    def __init__(self): self.docs = {}
    def add(self, doc, title, url, text, date=""): self.docs[doc] = {"doc": doc, "title": title, "url": url, "date": date, "text": text}; return self.docs[doc]
    def get(self, doc): return self.docs.get(doc)

    async def paper(self, ident):
        ident = arxiv_id(ident)
        if not ident: raise ValueError("write an arXiv id, such as 2505.17612")
        if d := self.get(f"arxiv:{ident}"): return d
        found = entries(await fetch(f"https://export.arxiv.org/api/query?id_list={ident}"))
        if not found or not field(found[0], "title"): raise ValueError(f"arXiv has no paper {ident}")
        for url in (f"https://arxiv.org/html/{ident}", f"https://ar5iv.labs.arxiv.org/html/{ident}"):
            try: text = text_of(await fetch(url))
            except ValueError: continue
            if len(text.split()) > 1500: return self.add(f"arxiv:{ident}", field(found[0], "title"), f"https://arxiv.org/abs/{ident}", text, field(found[0], "published")[:10])
        raise ValueError(f"paper {ident} has no HTML version to read")  # ponytail: no PDF reader; add one when a paper needs it


class Live:
    """The tools over live sources for one run. Has what the checks need: c, seen, log, used, limit."""
    def __init__(self, library=None, limit=16, say=None): self.say, self.c, self.seen, self.log, self.used, self.limit, self.draft = say, library or Library(), [], [], 0, limit, None
    def _note(self, tool, arg, docs): 
        self.log.append({"tool": tool, "input": arg, "docs": docs}); self.seen += docs
        if self.say: self.say(f"{tool}: {str(arg)[:110]} ({len(docs)} found)")

    async def search_papers(self, queries: list[str]) -> dict:
        """Runs up to 4 independent searches on arXiv. Each one returns 5 papers with their abstract.

        Args:
            queries: One entry per search, each with a few specific keywords.
        """
        out = []
        for q in list(queries)[:4]:
            terms, rows = re.findall(r"[\w.-]+", str(q))[:8], []
            async def ask(join, n): return entries(await fetch(f"https://export.arxiv.org/api/query?max_results={n}&search_query=" + join.join(f"all:{quote(w)}" for w in terms))) if terms else []
            try:
                found = await ask("+AND+", 5)
                if len(found) < 5:  # arXiv wanted every word: add the papers that have most of them
                    share = lambda e: sum(w.lower() in (field(e, "title") + " " + field(e, "summary")).lower() for w in terms); have = {field(e, "id") for e in found}
                    found = (found + sorted((e for e in await ask("+OR+", 40) if field(e, "id") not in have), key=share, reverse=True))[:5]
            except ValueError as e: out.append({"query": q, "error": str(e)}); continue
            for e in found:
                if not (i := arxiv_id(field(e, "id"))): continue
                doc = f"arxiv-abstract:{i}"; self.c.add(doc, field(e, "title"), f"https://arxiv.org/abs/{i}", field(e, "title") + ". " + field(e, "summary"), field(e, "published")[:10])
                rows.append({"doc": doc, "paper": i, "title": field(e, "title"), "date": field(e, "published")[:10], "abstract": field(e, "summary")})
            self._note("search", str(q), [r["doc"] for r in rows]); out.append({"query": q, "results": rows})
        return {"searches": out}

    async def open_paper(self, paper: str, find: str) -> dict:
        """Opens the full text of one arXiv paper and returns its part most related to `find`, up to 900 words.

        Args:
            paper: The arXiv id, such as 2505.17612.
            find: Keywords of what you are looking for in it.
        """
        try: d = await self.c.paper(paper)
        except ValueError as e: return {"error": str(e)}
        self._note("open", f"{d['doc']}: {find}", [d["doc"]]); return {"doc": d["doc"], "title": d["title"], "text": passage(d["text"], find, 900)}

    async def search_repos(self, query: str) -> dict:
        """Searches GitHub repositories. Returns up to 6.

        Args:
            query: A few keywords, or an arXiv id to find the repositories that mention it in their README.
        """
        i = arxiv_id(query)
        try: found = json.loads(await fetch("https://api.github.com/search/repositories?per_page=6&q=" + quote(f"{i} in:readme" if i else query)))["items"]
        except ValueError as e: return {"error": str(e)}
        self._note("search", query, []); return {"repos": [{"repo": r["full_name"], "about": r["description"], "stars": r["stargazers_count"], "license": (r["license"] or {}).get("spdx_id")} for r in found]}

    async def repo_files(self, repo: str) -> dict:
        """Lists the code and text files of one GitHub repository, with their size in bytes.

        Args:
            repo: The repository, such as owner/name.
        """
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo): return {"error": "write owner/name"}
        try: tree = json.loads(await fetch(f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1"))["tree"]
        except ValueError as e: return {"error": str(e)}
        self._note("list", repo, []); return {"files": [f"{t['path']} ({t['size']})" for t in tree if t["type"] == "blob" and t["path"].endswith(CODE)][:300]}

    async def open_file(self, repo: str, path: str, find: str) -> dict:
        """Opens one file of a repository. A long file returns only its part most related to `find`, up to 1500 words.

        Args:
            repo: The repository, such as owner/name.
            path: The path of the file, as returned by repo_files, without the size.
            find: Keywords of what you are looking for in it.
        """
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in path: return {"error": "unknown file"}
        try: text = await fetch(f"https://raw.githubusercontent.com/{repo}/HEAD/{quote(path)}")
        except ValueError as e: return {"error": str(e)}
        d = self.c.add(f"github:{repo}/{path}", path, f"https://github.com/{repo}/blob/HEAD/{path}", text); self._note("open", f"{d['doc']}: {find}", [d["doc"]])
        return {"doc": d["doc"], "text": text if len(text.split()) <= 1500 else passage(text, find, 1500)}

    async def company_filings(self, ticker: str, form: str) -> dict:
        """Lists the latest filings of one company at the SEC, newest first.

        Args:
            ticker: The stock ticker, such as AAPL.
            form: The type of filing: 10-K for a year, 10-Q for a quarter, 8-K for an event.
        """
        try: cik = await self._cik(ticker); r = json.loads(await fetch(f"https://data.sec.gov/submissions/CIK{cik}.json"))["filings"]["recent"]
        except ValueError as e: return {"error": str(e)}
        rows = [{"filing": f"{int(cik)}/{a.replace('-', '')}/{d}", "form": f, "filed": t, "period": p} for a, d, f, t, p in zip(r["accessionNumber"], r["primaryDocument"], r["form"], r["filingDate"], r["reportDate"]) if f == form][:6]
        self._note("search", f"{ticker} {form}", []); return {"filings": rows}

    async def open_filing(self, filing: str, find: str) -> dict:
        """Opens one filing and returns its part most related to `find`, up to 900 words.

        Args:
            filing: The filing, as returned by company_filings.
            find: Keywords of what you are looking for in it.
        """
        if not re.fullmatch(r"\d+/\d+/[\w.-]+", filing): return {"error": "unknown filing"}
        url = f"https://www.sec.gov/Archives/edgar/data/{filing}"
        try: d = self.c.get(f"sec:{filing}") or self.c.add(f"sec:{filing}", filing, url, text_of(await fetch(url)))
        except ValueError as e: return {"error": str(e)}
        self._note("open", f"{d['doc']}: {find}", [d["doc"]]); return {"doc": d["doc"], "text": passage(d["text"], find, 900)}

    async def company_facts(self, ticker: str, names: list[str]) -> dict:
        """Returns reported numbers of one company from its yearly and quarterly filings, newest first. Use it for figures.

        Args:
            ticker: The stock ticker, such as AAPL.
            names: Up to 4 US-GAAP names, such as RevenueFromContractWithCustomerExcludingAssessedTax, Revenues, NetIncomeLoss, Assets, OperatingIncomeLoss.
        """
        try: cik = await self._cik(ticker)
        except ValueError as e: return {"error": str(e)}
        out = {}
        for n in [re.sub(r"\W", "", str(n)) for n in names][:4]:
            url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{n}.json"
            try: unit, rows = next(iter(json.loads(await fetch(url))["units"].items()))
            except ValueError: out[n] = "not reported with this name"; continue
            last = {(r.get("start") or "", r["end"]): r for r in rows}  # the latest filing that reports a period wins
            text = "\n".join(f"{ticker.upper()} {n} from {s} to {e}: {r['val']} {unit} (form {r['form']}, filed {r['filed']})" for (s, e), r in sorted(last.items(), key=lambda x: (x[0][1], x[0][0]), reverse=True)[:16])
            d = self.c.add(f"sec-facts:{ticker.upper()}/{n}", n, url, text); self._note("open", d["doc"], [d["doc"]]); out[n] = {"doc": d["doc"], "text": text}
        return out

    async def _cik(self, ticker):
        for r in json.loads(await fetch("https://www.sec.gov/files/company_tickers.json")).values():
            if r["ticker"] == ticker.upper(): return f"{r['cik_str']:010d}"
        raise ValueError(f"the SEC has no ticker {ticker}")
