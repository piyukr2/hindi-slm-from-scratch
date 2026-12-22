"""
WHAT: Scrapes Hindi news articles from public websites.
WHY: We need ≥20% of our training data to be "manually collected."
      Scraping counts as manual collection per the project spec.
HOW: We fetch article pages, extract the main text, and save clean Hindi text.

This script is meant to be run on your local machine (not Colab) since
it makes many HTTP requests. Run it, then upload the output to Google Drive.
"""

import requests
from bs4 import BeautifulSoup
import re
import time
import os
import json

# ⚠️ VIVA: Unicode range for Devanagari script (used by both Hindi and Nepali)
# \u0900-\u097F is the main Devanagari block in Unicode
DEVANAGARI_RANGE = r'[\u0900-\u097F]'

def is_mostly_hindi(text, threshold=0.5):
    """
    Check if a string is at least 50% Devanagari characters.
    WHY: Web pages mix Hindi with English navigation, ads, etc.
         We only want lines that are actually Hindi content.

    ⚠️ VIVA: We count Devanagari chars vs total non-space chars.
    If more than half are Devanagari, it's a Hindi line.
    """
    if len(text.strip()) == 0:
        return False
    non_space = text.replace(" ", "")
    if len(non_space) == 0:
        return False
    devanagari_count = len(re.findall(DEVANAGARI_RANGE, non_space))
    return (devanagari_count / len(non_space)) >= threshold


def clean_text(raw_html_text):
    """
    Clean a raw string extracted from HTML.

    Steps:
    1. Remove URLs (http://... or www....)
    2. Remove extra whitespace
    3. Keep only lines that are mostly Hindi
    4. Skip very short lines (< 10 chars) — usually buttons/nav
    """
    # Remove URLs
    text = re.sub(r'https?://\S+', '', raw_html_text)
    text = re.sub(r'www\.\S+', '', text)

    # Split into lines, clean each
    lines = text.split('\n')
    clean_lines = []
    for line in lines:
        line = line.strip()
        # ⚠️ VIVA: Why 10 chars? Shorter lines are usually navigation
        # elements like "होम" (Home) or "अगला" (Next), not real content.
        if len(line) < 10:
            continue
        if is_mostly_hindi(line):
            clean_lines.append(line)

    return '\n'.join(clean_lines)


def scrape_article(url, session):
    """
    Fetch one URL and extract text from paragraph tags.
    WHY paragraph tags? News articles put their content in <p> tags.
    Headers, navbars, footers use <div>, <nav>, <header> etc.
    """
    try:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        # Remove script and style elements — they contain code, not text
        for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
            tag.decompose()

        # Extract text from paragraph tags
        paragraphs = soup.find_all('p')
        text = '\n'.join(p.get_text() for p in paragraphs)
        return clean_text(text)

    except Exception as e:
        print(f"  Failed to scrape {url}: {e}")
        return ""


def scrape_dainik_jagran_sitemap(session, max_articles=500):
    """
    Scrape article URLs from Dainik Jagran (popular Hindi newspaper).
    Strategy: visit several category + state index pages (one request each)
    and collect links from all of them. A single index page only lists its
    newest ~20 articles, so we need many pages to reach a useful volume.

    ⚠️ VIVA: Jagran article URLs end in a 6+ digit numeric article ID,
    e.g. ".../national-...-40477965.html". Category/nav pages (like
    "national-news-hindi.html" itself) don't have that numeric suffix, so
    matching on it — instead of just "/news/" + ".html" — filters those out.
    """
    category_pages = [
        "https://www.jagran.com/news/national-news-hindi.html",
        "https://www.jagran.com/news/world-news-hindi.html",
        "https://www.jagran.com/news/business-news-hindi.html",
        "https://www.jagran.com/news/education-news-hindi.html",
        "https://www.jagran.com/news/job-news-hindi.html",
        "https://www.jagran.com/uttar-pradesh",
        "https://www.jagran.com/bihar",
        "https://www.jagran.com/rajasthan",
        "https://www.jagran.com/madhya-pradesh",
        "https://www.jagran.com/haryana",
        "https://www.jagran.com/punjab",
        "https://www.jagran.com/delhi-ncr",
        "https://www.jagran.com/maharashtra",
        "https://www.jagran.com/chhattisgarh",
        "https://www.jagran.com/jharkhand",
        "https://www.jagran.com/himachal-pradesh",
        "https://www.jagran.com/uttarakhand",
        "https://www.jagran.com/news/career-news-hindi.html",
    ]
    article_id_pattern = re.compile(r'-\d{6,}\.html$')
    article_urls = []

    print("Finding article URLs from Dainik Jagran...")
    for page_url in category_pages:
        try:
            resp = session.get(page_url, timeout=15)
            soup = BeautifulSoup(resp.content, 'html.parser')
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if article_id_pattern.search(href):
                    full_url = href if href.startswith('http') else f"https://www.jagran.com{href}"
                    if full_url not in article_urls:
                        article_urls.append(full_url)
                        if len(article_urls) >= max_articles:
                            break
        except Exception as e:
            print(f"  Failed to get {page_url}: {e}")
        if len(article_urls) >= max_articles:
            break

    print(f"Found {len(article_urls)} article URLs")
    return article_urls


def scrape_navbharat_times(session, max_articles=500):
    """
    Scrape from NavBharat Times — another major Hindi news site.

    ⚠️ VIVA: The old articlelist URL (.../articlelist/878156602.cms) now
    404s — the site restructured its URLs. The homepage and a couple of
    section pages still work and list current article links directly.
    """
    category_pages = [
        "https://navbharattimes.indiatimes.com/",
        "https://navbharattimes.indiatimes.com/tech",
    ]
    article_urls = []

    print("Finding article URLs from NavBharat Times...")
    for page_url in category_pages:
        try:
            resp = session.get(page_url, timeout=15)
            soup = BeautifulSoup(resp.content, 'html.parser')
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if '/articleshow/' in href:
                    full_url = href if href.startswith('http') else f"https://navbharattimes.indiatimes.com{href}"
                    if full_url not in article_urls:
                        article_urls.append(full_url)
                        if len(article_urls) >= max_articles:
                            break
        except Exception as e:
            print(f"  Failed to get {page_url}: {e}")
        if len(article_urls) >= max_articles:
            break

    print(f"Found {len(article_urls)} article URLs")
    return article_urls


def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_file = os.path.join(output_dir, "hindi_scraped.txt")
    stats_file = os.path.join(output_dir, "scrape_stats.json")

    # Use a session for connection reuse (faster)
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (compatible; student-research-project)'
    })

    all_text = []
    stats = {"sources": {}, "total_chars": 0, "total_lines": 0}

    # Scrape from each source
    sources = [
        ("Dainik Jagran", scrape_dainik_jagran_sitemap),
        ("NavBharat Times", scrape_navbharat_times),
    ]

    for source_name, url_finder in sources:
        print(f"\n--- Scraping {source_name} ---")
        urls = url_finder(session, max_articles=500)
        source_text = []

        for i, url in enumerate(urls):
            print(f"  [{i+1}/{len(urls)}] Scraping...")
            text = scrape_article(url, session)
            if text:
                source_text.append(text)

            # ⚠️ VIVA: Polite scraping — wait 1 second between requests
            # so we don't overload the server (ethical web scraping)
            time.sleep(1)

        combined = '\n\n'.join(source_text)
        all_text.append(combined)
        stats["sources"][source_name] = {
            "articles_scraped": len(source_text),
            "chars": len(combined),
        }
        print(f"  Got {len(source_text)} articles, {len(combined)} chars")

    # Write all scraped text to one file
    final_text = '\n\n'.join(all_text)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_text)

    stats["total_chars"] = len(final_text)
    stats["total_lines"] = final_text.count('\n') + 1

    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n=== DONE ===")
    print(f"Saved {stats['total_chars']} chars to {output_file}")
    print(f"Stats saved to {stats_file}")


if __name__ == "__main__":
    main()
