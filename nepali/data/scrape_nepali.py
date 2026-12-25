"""
WHAT: Large-scale Nepali news scraper using SITEMAPS for URL discovery,
      concurrent fetching, and resumable incremental saving.
WHY:  Same reasoning as the Hindi scraper (hindi/data/scrape_hindi.py) —
      we need tens of millions of characters of manually-scraped text to
      legitimately support a large total corpus at >=20% manual share.
HOW:  Identical pipeline to the Hindi scraper: discover each site's
      sitemap via its robots.txt, recursively walk the sitemap tree,
      filter to article-like URLs, then scrape concurrently with
      per-domain rate limiting (respecting each site's own Crawl-delay
      when it specifies one) and incremental, resumable saving.

SITES CHOSEN: We checked several Nepali news sites' robots.txt live.
Ekantipur declares an ambiguous "content signal" policy around AI
training use (neither an explicit yes nor no) and has no discoverable
sitemap via our method, so we leave it out rather than guess a URL for
it. Setopati, Khabarhub, and Nayapatrika all cleanly declare sitemaps.
OnlineKhabar has no sitemap at all, so we keep the older "grab links off
the homepage" method for it as a supplementary (smaller) source.

RUNTIME: Expect 1-3+ hours depending on TARGET_CHARS. Safe to interrupt
and re-run — it resumes from where it left off.
"""

import requests
from bs4 import BeautifulSoup
import re
import os
import json
import time
import gzip
import threading
import itertools
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

# ===== CONFIGURATION =====
# See hindi/data/scrape_hindi.py for detailed reasoning behind each value.

# ⚠️ VIVA: Raised for the same reason as the Hindi scraper — only
# ~55% of raw scraped characters survive cleaning + dedup. Nepali is
# explicitly our LOWER-RESOURCE language, so the project spec allows
# falling short of the 500M-token target with an honest, documented
# shortfall (see the "if total_chars < 500M" note in prepare_data.py).
# Still, we raise the target and add more sites to get as close as the
# actual available Nepali web content allows — this script safely
# stops early and reports "ran out of candidate URLs" if it exhausts
# everything before reaching TARGET_CHARS, which is an expected outcome
# here, not a bug.
TARGET_CHARS = 900_000_000
MAX_URLS_PER_SITE = 60_000
MAX_WORKERS = 12
MIN_DOMAIN_INTERVAL = 0.5
REQUEST_TIMEOUT = 15

DEVANAGARI_RANGE = r'[\u0900-\u097F]'

# Sites with confirmed, discoverable sitemaps (verified live before writing
# this script, by reading each site's actual robots.txt — not guessed).
# ⚠️ VIVA: more sites = more unique content per raw character scraped,
# since different sites don't share the same boilerplate/bylines that
# inflate duplication when scraping too heavily from one site.
SITES = [
    {"name": "Setopati", "homepage": "https://www.setopati.com/"},
    {"name": "Khabarhub", "homepage": "https://khabarhub.com/"},
    {"name": "Nayapatrika", "homepage": "https://nayapatrikadaily.com/"},
    {"name": "Ratopati", "homepage": "https://ratopati.com/"},
    {"name": "Nagarik News", "homepage": "https://nagariknews.nagariknetwork.com/"},
    {"name": "Ujyaalo Online", "homepage": "https://www.ujyaaloonline.com/"},
    {"name": "Lokaantar", "homepage": "https://lokaantar.com/"},
]

# OnlineKhabar has no sitemap we could discover, so it gets the older,
# smaller-scale "scrape links off the homepage" method as a bonus source.
LISTING_PAGE_SITES = [
    {"name": "OnlineKhabar", "homepage": "https://www.onlinekhabar.com/"},
]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "nepali_scraped.txt")
VISITED_FILE = os.path.join(SCRIPT_DIR, "scraped_urls_state.json")
STATS_FILE = os.path.join(SCRIPT_DIR, "scrape_stats.json")


# ============================================================
#  POLITE, PER-DOMAIN RATE LIMITING
# ============================================================

class DomainRateLimiter:
    """
    Enforces a minimum delay between requests to the SAME domain, even
    with multiple worker threads running. See hindi/data/scrape_hindi.py
    for the detailed explanation.
    """

    def __init__(self, default_interval=MIN_DOMAIN_INTERVAL):
        self.default_interval = default_interval
        self.domain_intervals = {}
        self.last_request_time = {}
        self.lock = threading.Lock()

    def set_min_interval(self, domain, seconds):
        """Override the delay for one domain (e.g. from its Crawl-delay)."""
        with self.lock:
            current = self.domain_intervals.get(domain, self.default_interval)
            self.domain_intervals[domain] = max(current, seconds)

    def wait(self, domain):
        with self.lock:
            interval = self.domain_intervals.get(domain, self.default_interval)
            now = time.time()
            last = self.last_request_time.get(domain, 0)
            elapsed = now - last
            if elapsed < interval:
                time.sleep(interval - elapsed)
            self.last_request_time[domain] = time.time()


# ============================================================
#  TEXT CLEANING
# ============================================================

def is_mostly_devanagari(text, threshold=0.5):
    """Check if a string is at least 50% Devanagari characters."""
    if len(text.strip()) == 0:
        return False
    non_space = text.replace(" ", "")
    if len(non_space) == 0:
        return False
    devanagari_count = len(re.findall(DEVANAGARI_RANGE, non_space))
    return (devanagari_count / len(non_space)) >= threshold


def clean_text(raw_html_text):
    """Remove URLs, keep only Devanagari-majority lines of reasonable length."""
    text = re.sub(r'https?://\S+', '', raw_html_text)
    text = re.sub(r'www\.\S+', '', text)

    lines = text.split('\n')
    clean_lines = []
    for line in lines:
        line = line.strip()
        if len(line) < 10:
            continue
        if is_mostly_devanagari(line):
            clean_lines.append(line)

    return '\n'.join(clean_lines)


# ============================================================
#  SITEMAP DISCOVERY AND PARSING
# ============================================================

def discover_sitemaps_from_robots(session, homepage, rate_limiter):
    """
    Read a site's robots.txt for "Sitemap:" and "Crawl-delay:" lines.
    See hindi/data/scrape_hindi.py for the detailed explanation.
    """
    domain = urlparse(homepage).netloc
    robots_url = urljoin(homepage, '/robots.txt')

    rate_limiter.wait(domain)
    try:
        resp = session.get(robots_url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except Exception as e:
        print(f"    Could not fetch robots.txt for {domain}: {e}")
        return [], None

    sitemaps = []
    crawl_delay = None
    for line in resp.text.splitlines():
        line = line.strip()
        if line.lower().startswith('sitemap:'):
            sitemap_url = line.split(':', 1)[1].strip()
            sitemaps.append(sitemap_url)
        elif line.lower().startswith('crawl-delay:'):
            try:
                crawl_delay = float(line.split(':', 1)[1].strip())
            except ValueError:
                pass

    return sitemaps, crawl_delay


def fetch_sitemap_bytes(session, sitemap_url, rate_limiter):
    """Download a sitemap file, transparently handling gzip compression."""
    domain = urlparse(sitemap_url).netloc
    rate_limiter.wait(domain)

    resp = session.get(sitemap_url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    content = resp.content

    if sitemap_url.endswith('.gz') or content[:2] == b'\x1f\x8b':
        content = gzip.decompress(content)

    return content


def parse_sitemap_xml(content):
    """Parse sitemap XML and return (is_index, list_of_urls)."""
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return False, []

    root_tag = root.tag.split('}')[-1].lower()
    is_index = (root_tag == 'sitemapindex')

    urls = []
    for elem in root.iter():
        local_tag = elem.tag.split('}')[-1].lower()
        if local_tag == 'loc' and elem.text:
            urls.append(elem.text.strip())

    return is_index, urls


def collect_article_urls(session, sitemap_url, rate_limiter, max_urls,
                          max_child_sitemaps=60, depth=0, max_depth=3):
    """Recursively walk a sitemap tree and collect article URLs."""
    if depth > max_depth:
        return []

    try:
        content = fetch_sitemap_bytes(session, sitemap_url, rate_limiter)
    except Exception as e:
        print(f"    Failed to fetch sitemap {sitemap_url}: {e}")
        return []

    is_index, locs = parse_sitemap_xml(content)
    collected = []

    if is_index:
        for child_url in reversed(locs[:max_child_sitemaps]):
            if len(collected) >= max_urls:
                break
            child_urls = collect_article_urls(
                session, child_url, rate_limiter,
                max_urls - len(collected), max_child_sitemaps,
                depth=depth + 1, max_depth=max_depth,
            )
            collected.extend(child_urls)
    else:
        collected.extend(locs)

    return collected[:max_urls]


def looks_like_article_url(url):
    """Heuristic filter for article-like (vs. tag/category/utility) URLs."""
    path = urlparse(url).path.lower()
    bad_keywords = [
        '/tag/', '/tags/', '/category/', '/author/', '/about', '/privacy',
        '/contact', '/trend/', '/search', '/login', '/subscribe',
        '/video/', '/videos/', '/gallery/', '/photos/', '/photo-gallery',
        '.jpg', '.png', '.pdf',
    ]
    if any(k in path for k in bad_keywords):
        return False
    if len(path) < 10:
        return False
    return True


# ============================================================
#  SUPPLEMENTARY: OLD LISTING-PAGE METHOD (for sites with no sitemap)
# ============================================================

def discover_urls_from_homepage(session, homepage, rate_limiter, max_urls=500):
    """
    Fallback for sites without a discoverable sitemap: just grab every
    link off the homepage that looks like it points to the same domain.
    Much smaller yield than a sitemap, but still useful as a bonus source.
    """
    domain = urlparse(homepage).netloc
    rate_limiter.wait(domain)

    try:
        resp = session.get(homepage, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except Exception as e:
        print(f"    Could not fetch homepage {homepage}: {e}")
        return []

    soup = BeautifulSoup(resp.content, 'html.parser')
    urls = []
    for a_tag in soup.find_all('a', href=True):
        href = a_tag['href']
        full_url = href if href.startswith('http') else urljoin(homepage, href)
        if urlparse(full_url).netloc == domain and full_url not in urls:
            urls.append(full_url)
            if len(urls) >= max_urls:
                break

    return urls


# ============================================================
#  ARTICLE FETCHING AND TEXT EXTRACTION
# ============================================================

def scrape_article(session, url, rate_limiter):
    """Fetch one URL and extract cleaned Nepali text from its <p> tags."""
    domain = urlparse(url).netloc
    rate_limiter.wait(domain)

    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
            tag.decompose()

        paragraphs = soup.find_all('p')
        text = '\n'.join(p.get_text() for p in paragraphs)
        return clean_text(text)

    except Exception:
        return ""


# ============================================================
#  RESUMABLE STATE
# ============================================================

def load_visited_urls():
    if os.path.exists(VISITED_FILE):
        with open(VISITED_FILE, 'r', encoding='utf-8') as f:
            return set(json.load(f))
    return set()


def save_visited_urls(visited_urls):
    with open(VISITED_FILE, 'w', encoding='utf-8') as f:
        json.dump(list(visited_urls), f)


# ============================================================
#  MAIN SCRAPING PIPELINE
# ============================================================

def main():
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (compatible; student-research-project)'
    })
    rate_limiter = DomainRateLimiter()

    visited_urls = load_visited_urls()
    print(f"Resuming — {len(visited_urls)} URLs already scraped in previous runs.\n")

    total_chars = 0
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            total_chars = len(f.read())
    print(f"Already have {total_chars:,} characters. Target: {TARGET_CHARS:,}\n")

    if total_chars >= TARGET_CHARS:
        print("Target already reached! Nothing to do.")
        return

    # ===== STEP 1: Discover article URLs =====
    print("=" * 60)
    print("STEP 1: Discovering article URLs")
    print("=" * 60)

    all_candidate_urls = []
    stats = {"sources": {}}

    for site in SITES:
        name, homepage = site["name"], site["homepage"]
        print(f"\n--- {name} ({homepage}) ---")

        sitemap_urls, crawl_delay = discover_sitemaps_from_robots(session, homepage, rate_limiter)

        if crawl_delay is not None:
            domain = urlparse(homepage).netloc
            rate_limiter.set_min_interval(domain, crawl_delay)
            print(f"    Site requested Crawl-delay: {crawl_delay}s — honoring it")

        if not sitemap_urls:
            print(f"    No sitemap declared in robots.txt — skipping this site.")
            stats["sources"][name] = {"sitemap_found": False, "urls_found": 0}
            continue

        print(f"    Found {len(sitemap_urls)} sitemap(s) in robots.txt")

        site_urls = []
        for sitemap_url in sitemap_urls:
            if len(site_urls) >= MAX_URLS_PER_SITE:
                break
            urls = collect_article_urls(
                session, sitemap_url, rate_limiter,
                max_urls=MAX_URLS_PER_SITE - len(site_urls),
            )
            site_urls.extend(urls)

        site_urls = [u for u in site_urls if looks_like_article_url(u) and u not in visited_urls]
        print(f"    {len(site_urls)} new candidate article URLs")
        stats["sources"][name] = {"sitemap_found": True, "urls_found": len(site_urls)}
        all_candidate_urls.extend((u, name) for u in site_urls)

    # Supplementary: sites without sitemaps, via homepage link scraping
    for site in LISTING_PAGE_SITES:
        name, homepage = site["name"], site["homepage"]
        print(f"\n--- {name} (homepage links, no sitemap available) ---")
        urls = discover_urls_from_homepage(session, homepage, rate_limiter, max_urls=500)
        urls = [u for u in urls if looks_like_article_url(u) and u not in visited_urls]
        print(f"    {len(urls)} new candidate article URLs")
        stats["sources"][name] = {"sitemap_found": False, "urls_found": len(urls)}
        all_candidate_urls.extend((u, name) for u in urls)

    print(f"\nTotal candidate URLs across all sites: {len(all_candidate_urls):,}")

    if not all_candidate_urls:
        print("No new URLs to scrape.")
        return

    # ===== STEP 2: Scrape articles concurrently, saving incrementally =====
    print("\n" + "=" * 60)
    print("STEP 2: Scraping articles (concurrent, resumable)")
    print("=" * 60)

    articles_scraped = 0
    articles_failed = 0
    last_save_time = time.time()

    BATCH_SIZE = 200
    url_iterator = iter(all_candidate_urls)

    with open(OUTPUT_FILE, 'a', encoding='utf-8') as out_f:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            while total_chars < TARGET_CHARS:
                batch = list(itertools.islice(url_iterator, BATCH_SIZE))
                if not batch:
                    print("\nRan out of candidate URLs before reaching the target.")
                    break

                future_to_url = {
                    executor.submit(scrape_article, session, url, rate_limiter): (url, source)
                    for url, source in batch
                }

                for future in as_completed(future_to_url):
                    url, source = future_to_url[future]
                    visited_urls.add(url)

                    try:
                        text = future.result()
                    except Exception:
                        text = ""

                    if text:
                        out_f.write(text + "\n\n")
                        out_f.flush()
                        total_chars += len(text)
                        articles_scraped += 1
                    else:
                        articles_failed += 1

                    if (articles_scraped + articles_failed) % 50 == 0:
                        print(f"  Scraped: {articles_scraped:,} | Failed: {articles_failed:,} | "
                              f"Chars: {total_chars:,} / {TARGET_CHARS:,} "
                              f"({100*total_chars/TARGET_CHARS:.1f}%)")

                    if time.time() - last_save_time > 30:
                        save_visited_urls(visited_urls)
                        last_save_time = time.time()

                if total_chars >= TARGET_CHARS:
                    print(f"\nTarget of {TARGET_CHARS:,} characters reached — stopping.")
                    break

    save_visited_urls(visited_urls)

    stats["total_chars"] = total_chars
    stats["total_articles_scraped"] = articles_scraped
    stats["total_articles_failed"] = articles_failed
    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n=== DONE ===")
    print(f"Total characters: {total_chars:,}")
    print(f"Articles scraped this run: {articles_scraped:,}")
    print(f"Articles failed this run: {articles_failed:,}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"If you need more, just re-run this script — it resumes automatically.")


if __name__ == "__main__":
    main()
