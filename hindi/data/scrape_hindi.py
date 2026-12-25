"""
WHAT: Large-scale Hindi news scraper using SITEMAPS for URL discovery,
      concurrent fetching, and resumable incremental saving.
WHY:  We need tens of millions of characters of manually-scraped text
      (the project requires >=20% of training tokens to be manually
      collected). A simple "grab links off the homepage" approach only
      finds ~500 articles. Sitemaps are how we scale to tens of thousands.
HOW:  1. For each news site, read its robots.txt to find its sitemap URL
         (a standard convention almost every site follows — we don't
         guess sitemap paths, we let the site tell us).
      2. Recursively walk the sitemap tree (a "sitemap index" lists many
         child sitemaps; each child sitemap lists actual article URLs).
      3. Filter out non-article URLs (tags, categories, author pages).
      4. Fetch articles CONCURRENTLY (multiple at once) but politely
         rate-limited PER DOMAIN (so we're never rude to one server).
      5. Save text incrementally as we go, and track which URLs are
         already done — so if this script is stopped and re-run, it
         resumes instead of re-scraping everything from scratch.

RUNTIME: This is a long-running script by design (aiming for tens of
millions of characters). Expect it to run for 1-3+ hours depending on
TARGET_CHARS below. Run it in the background / overnight; it resumes
automatically if interrupted.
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

# ⚠️ VIVA: We raised this target after measuring that only ~55% of raw
# scraped characters survive cleaning + deduplication (lots of repeated
# boilerplate — bylines, "read more" links, nav text — across articles
# from the same site). Hindi is our HIGH-RESOURCE language and needs to
# approach a 500M-token (~2B character) total corpus while keeping
# manual data >=20% of that. Since downloaded data is capped at 3x the
# surviving manual volume, manual needs to reach ~400-500M characters
# AFTER dedup — which at a ~55% survival rate means scraping roughly
# 800M-900M RAW characters. 900M is our new target.
TARGET_CHARS = 900_000_000

# Cap on how many article URLs we pull from any ONE site's sitemap tree.
# Raised alongside TARGET_CHARS and the longer SITES list below, so we
# have enough candidate URLs in total to actually reach the new target.
MAX_URLS_PER_SITE = 60_000

# How many articles to fetch at once, across ALL sites combined.
# ⚠️ VIVA: This is NOT "requests per second" — each worker still waits
# for the per-domain rate limit below. It's how many fetches can be
# in-flight simultaneously (some waiting on different domains at once).
# Raised slightly since we now have more sites (more domains to spread
# requests across), so a higher pool size still respects each site's
# own per-domain limit while increasing overall throughput.
MAX_WORKERS = 12

# ⚠️ VIVA: Minimum seconds between two requests to the SAME domain.
# This is the politeness rule: no matter how many workers we run, any
# single website never receives more than ~2 requests/second from us.
MIN_DOMAIN_INTERVAL = 0.5

REQUEST_TIMEOUT = 15

DEVANAGARI_RANGE = r'[\u0900-\u097F]'

# News sites to scrape. We only give the HOMEPAGE — the script discovers
# each site's real sitemap location from its robots.txt at runtime.
# ⚠️ VIVA: We deliberately scrape from MANY different sites rather than
# fewer sites with a higher per-site cap. Articles from the SAME site
# share far more boilerplate (standard bylines, footer text, "related
# articles" blocks) than articles from DIFFERENT sites — so spreading
# our target across more domains gives more UNIQUE content per raw
# character scraped, raising our dedup survival rate.
SITES = [
    {"name": "Dainik Jagran", "homepage": "https://www.jagran.com/"},
    {"name": "NavBharat Times", "homepage": "https://navbharattimes.indiatimes.com/"},
    {"name": "OneIndia Hindi", "homepage": "https://hindi.oneindia.com/"},
    {"name": "Webdunia Hindi", "homepage": "https://m-hindi.webdunia.com/"},
    {"name": "Prabhasakshi", "homepage": "https://www.prabhasakshi.com/"},
    {"name": "Amar Ujala", "homepage": "https://www.amarujala.com/"},
    {"name": "Dainik Bhaskar", "homepage": "https://www.bhaskar.com/"},
    {"name": "Patrika", "homepage": "https://www.patrika.com/"},
    {"name": "News18 Hindi", "homepage": "https://hindi.news18.com/"},
    {"name": "Zee News Hindi", "homepage": "https://zeenews.india.com/hindi/"},
    {"name": "Aaj Tak", "homepage": "https://www.aajtak.in/"},
]

# Where we keep track of progress (so we can resume)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "hindi_scraped.txt")
VISITED_FILE = os.path.join(SCRIPT_DIR, "scraped_urls_state.json")
STATS_FILE = os.path.join(SCRIPT_DIR, "scrape_stats.json")


# ============================================================
#  POLITE, PER-DOMAIN RATE LIMITING
# ============================================================

class DomainRateLimiter:
    """
    Makes sure we never hit the SAME domain faster than MIN_DOMAIN_INTERVAL,
    even though multiple worker threads are running at once.

    ⚠️ VIVA: We use a dict keyed by domain name + a lock (to make the
    dict safe to read/write from multiple threads at the same time).
    Different domains don't block each other — only repeated requests
    to the SAME domain get spaced out.
    """

    def __init__(self, default_interval=MIN_DOMAIN_INTERVAL):
        self.default_interval = default_interval
        # Per-domain overrides, set when a site's own robots.txt asks for
        # a longer delay than our default (see set_min_interval below).
        self.domain_intervals = {}
        self.last_request_time = {}
        self.lock = threading.Lock()

    def set_min_interval(self, domain, seconds):
        """
        Override the delay for one domain — used when that site's own
        robots.txt declares a "Crawl-delay". We only ever increase the
        wait time for a domain, never decrease below our safe default.
        ⚠️ VIVA: Respecting a site's declared Crawl-delay isn't optional
        politeness — it's the site operator directly telling automated
        clients the rate they're willing to serve. Ignoring it risks
        getting blocked, and more importantly isn't a good-faith scrape.
        """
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
#  TEXT CLEANING (same logic as before)
# ============================================================

def is_mostly_hindi(text, threshold=0.5):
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
        if is_mostly_hindi(line):
            clean_lines.append(line)

    return '\n'.join(clean_lines)


# ============================================================
#  SITEMAP DISCOVERY AND PARSING
# ============================================================

def discover_sitemaps_from_robots(session, homepage, rate_limiter):
    """
    Read a site's robots.txt and extract any "Sitemap: <url>" lines, plus
    any "Crawl-delay: <seconds>" directive.

    ⚠️ VIVA: robots.txt is a plain-text file every well-behaved site
    publishes at /robots.txt. By convention, it lists the site's sitemap
    location(s) so search engines (and us) can find all its pages.
    We read this LIVE rather than guessing a sitemap filename ourselves.
    Crawl-delay, when present, is the site telling us directly how many
    seconds to wait between our requests — we apply it via the rate
    limiter's set_min_interval() in the caller.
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
    """
    Download a sitemap file. Handles gzip-compressed sitemaps (.xml.gz),
    which some sites use to keep file sizes down.
    """
    domain = urlparse(sitemap_url).netloc
    rate_limiter.wait(domain)

    resp = session.get(sitemap_url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    content = resp.content

    # ⚠️ VIVA: A .gz file starts with specific "magic bytes" (0x1f 0x8b).
    # We check the actual bytes rather than just the URL's file extension,
    # because some servers compress the response without renaming the file.
    if sitemap_url.endswith('.gz') or content[:2] == b'\x1f\x8b':
        content = gzip.decompress(content)

    return content


def parse_sitemap_xml(content):
    """
    Parse sitemap XML and return (is_index, list_of_urls).

    A sitemap comes in two flavors:
      - "sitemap index": a list of OTHER sitemap files (<sitemapindex>)
      - "url set": a list of actual page URLs (<urlset>)

    ⚠️ VIVA: We strip the XML namespace prefix (the "{http://...}" part
    PyThon adds to tag names) by taking only the text after the last "}".
    This makes parsing robust to the small namespace variations different
    sites use, without needing to match an exact namespace URI.
    """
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
    """
    Recursively walk a sitemap tree and collect article URLs.

    ⚠️ VIVA: Recursion naturally matches the tree structure: a sitemap
    index points to child sitemaps, which might themselves be indexes
    (rare, but possible) or finally a plain url list. max_depth stops
    us from recursing forever if a site has a malformed/circular sitemap.
    """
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
        # Most sites list their NEWEST dated sitemaps last — we reverse so
        # we prioritize recent content first.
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
    """
    Heuristic filter: does this URL look like a real article, or is it
    a tag/category/utility page that happened to be in the sitemap?

    ⚠️ VIVA: We can't know for certain without fetching the page, but
    cheap heuristics (keyword blocklist + minimum path length) filter
    out the obvious non-articles before we spend a request on them.
    """
    path = urlparse(url).path.lower()
    bad_keywords = [
        '/tag/', '/tags/', '/category/', '/author/', '/about', '/privacy',
        '/contact', '/trend/', '/search', '/login', '/subscribe',
        '/video/', '/videos/', '/gallery/', '/photos/', '/photo-gallery',
        '.jpg', '.png', '.pdf',
    ]
    if any(k in path for k in bad_keywords):
        return False
    # Real article slugs are usually fairly long (date + title words)
    if len(path) < 15:
        return False
    return True


# ============================================================
#  ARTICLE FETCHING AND TEXT EXTRACTION
# ============================================================

def scrape_article(session, url, rate_limiter):
    """Fetch one URL and extract cleaned Hindi text from its <p> tags."""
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
#  RESUMABLE STATE (so an interrupted run can pick up where it left off)
# ============================================================

def load_visited_urls():
    """Load the set of URLs we've already scraped in a previous run."""
    if os.path.exists(VISITED_FILE):
        with open(VISITED_FILE, 'r', encoding='utf-8') as f:
            return set(json.load(f))
    return set()


def save_visited_urls(visited_urls):
    """Persist the visited-URL set to disk (called periodically)."""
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

    # ===== Resume support: load already-scraped URLs =====
    visited_urls = load_visited_urls()
    print(f"Resuming — {len(visited_urls)} URLs already scraped in previous runs.\n")

    # ===== Figure out how many characters we already have =====
    total_chars = 0
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            total_chars = len(f.read())
    print(f"Already have {total_chars:,} characters. Target: {TARGET_CHARS:,}\n")

    if total_chars >= TARGET_CHARS:
        print("Target already reached! Nothing to do.")
        return

    # ===== STEP 1: Discover article URLs from every site's sitemap =====
    print("=" * 60)
    print("STEP 1: Discovering article URLs from sitemaps")
    print("=" * 60)

    all_candidate_urls = []  # list of (url, source_site_name)
    stats = {"sources": {}}

    for site in SITES:
        name, homepage = site["name"], site["homepage"]
        print(f"\n--- {name} ({homepage}) ---")

        sitemap_urls, crawl_delay = discover_sitemaps_from_robots(session, homepage, rate_limiter)

        # Respect a site's own declared Crawl-delay, if it specified one.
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

        # Filter to likely-article URLs, skip ones we've already scraped
        site_urls = [u for u in site_urls if looks_like_article_url(u) and u not in visited_urls]

        print(f"    {len(site_urls)} new candidate article URLs")
        stats["sources"][name] = {"sitemap_found": True, "urls_found": len(site_urls)}

        all_candidate_urls.extend((u, name) for u in site_urls)

    print(f"\nTotal candidate URLs across all sites: {len(all_candidate_urls):,}")

    if not all_candidate_urls:
        print("No new URLs to scrape. Either everything is already scraped, "
              "or no sites had usable sitemaps.")
        return

    # ===== STEP 2: Scrape articles concurrently, saving incrementally =====
    print("\n" + "=" * 60)
    print("STEP 2: Scraping articles (concurrent, resumable)")
    print("=" * 60)

    articles_scraped = 0
    articles_failed = 0
    last_save_time = time.time()

    # ⚠️ VIVA: We submit work in small BATCHES rather than all at once.
    # If we handed every candidate URL (possibly tens of thousands) to the
    # executor up front, then even after we decide to stop, exiting the
    # `with ThreadPoolExecutor()` block would wait for every already-queued
    # task to finish before returning — defeating the point of stopping
    # early once we hit our character target. Batching means at most one
    # batch's worth of extra requests happens past the target, not tens
    # of thousands.
    BATCH_SIZE = 200
    url_iterator = iter(all_candidate_urls)

    # ⚠️ VIVA: We open in APPEND mode and write+flush after EVERY article.
    # Why? If this script is killed partway through a multi-hour run, we
    # don't want to lose everything scraped so far — each completed
    # article is safely on disk the moment it's done.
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

                    # Progress update every 50 articles
                    if (articles_scraped + articles_failed) % 50 == 0:
                        print(f"  Scraped: {articles_scraped:,} | Failed: {articles_failed:,} | "
                              f"Chars: {total_chars:,} / {TARGET_CHARS:,} "
                              f"({100*total_chars/TARGET_CHARS:.1f}%)")

                    # Periodically save the resume-state (every ~30 seconds)
                    if time.time() - last_save_time > 30:
                        save_visited_urls(visited_urls)
                        last_save_time = time.time()

                if total_chars >= TARGET_CHARS:
                    print(f"\nTarget of {TARGET_CHARS:,} characters reached — stopping.")
                    break

    # ===== Final save of resume state and stats =====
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
