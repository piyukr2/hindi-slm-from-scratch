"""
WHAT: Scrapes Nepali news articles from public websites.
WHY: We need ≥20% of our training data to be "manually collected."
HOW: Same approach as Hindi — fetch pages, extract <p> text, clean it.

Nepali uses Devanagari script (same as Hindi), so our is_mostly_devanagari
check works for both languages.
"""

import requests
from bs4 import BeautifulSoup
import re
import time
import os
import json

DEVANAGARI_RANGE = r'[\u0900-\u097F]'


def is_mostly_devanagari(text, threshold=0.5):
    """Same logic as Hindi — check if text is mostly Devanagari."""
    if len(text.strip()) == 0:
        return False
    non_space = text.replace(" ", "")
    if len(non_space) == 0:
        return False
    devanagari_count = len(re.findall(DEVANAGARI_RANGE, non_space))
    return (devanagari_count / len(non_space)) >= threshold


def clean_text(raw_text):
    """Remove URLs, short lines, and non-Devanagari lines."""
    text = re.sub(r'https?://\S+', '', raw_text)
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


def scrape_article(url, session):
    """Fetch one URL and extract text from paragraph tags."""
    try:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
            tag.decompose()

        paragraphs = soup.find_all('p')
        text = '\n'.join(p.get_text() for p in paragraphs)
        return clean_text(text)

    except Exception as e:
        print(f"  Failed to scrape {url}: {e}")
        return ""


def scrape_onlinekhabar(session, max_articles=500):
    """
    OnlineKhabar is one of Nepal's most popular news portals.
    Published in Nepali (Devanagari script).

    ⚠️ VIVA: visiting several section pages (not just the homepage) pulls in
    a wider set of articles instead of just the latest ~20 — each section
    shows its own recent articles, so the overlap between sections is low.
    """
    category_pages = [
        "https://www.onlinekhabar.com/content/news",
        "https://www.onlinekhabar.com/content/business",
        "https://www.onlinekhabar.com/content/sports",
        "https://www.onlinekhabar.com/content/entertainment",
    ]
    article_urls = []

    print("Finding article URLs from OnlineKhabar...")
    for page_url in category_pages:
        try:
            resp = session.get(page_url, timeout=15)
            soup = BeautifulSoup(resp.content, 'html.parser')
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if 'onlinekhabar.com' in href and '/20' in href:
                    if href not in article_urls:
                        article_urls.append(href)
                        if len(article_urls) >= max_articles:
                            break
        except Exception as e:
            print(f"  Failed to get {page_url}: {e}")
        if len(article_urls) >= max_articles:
            break

    print(f"Found {len(article_urls)} article URLs")
    return article_urls


def scrape_setopati(session, max_articles=500):
    """
    Setopati is another major Nepali news site.
    """
    category_pages = [
        "https://www.setopati.com/",
        "https://www.setopati.com/politics",
        "https://www.setopati.com/business",
        "https://www.setopati.com/sports",
    ]
    article_urls = []

    print("Finding article URLs from Setopati...")
    for page_url in category_pages:
        try:
            resp = session.get(page_url, timeout=15)
            soup = BeautifulSoup(resp.content, 'html.parser')
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if 'setopati.com' in href and len(href) > 30:
                    if href not in article_urls:
                        article_urls.append(href)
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
    output_file = os.path.join(output_dir, "nepali_scraped.txt")
    stats_file = os.path.join(output_dir, "scrape_stats.json")

    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (compatible; student-research-project)'
    })

    all_text = []
    stats = {"sources": {}, "total_chars": 0, "total_lines": 0}

    sources = [
        ("OnlineKhabar", scrape_onlinekhabar),
        ("Setopati", scrape_setopati),
    ]

    for source_name, url_finder in sources:
        print(f"\n--- Scraping {source_name} ---")
        urls = url_finder(session, max_articles=300)
        source_text = []

        for i, url in enumerate(urls):
            print(f"  [{i+1}/{len(urls)}] Scraping...")
            text = scrape_article(url, session)
            if text:
                source_text.append(text)
            time.sleep(1)  # Polite scraping

        combined = '\n\n'.join(source_text)
        all_text.append(combined)
        stats["sources"][source_name] = {
            "articles_scraped": len(source_text),
            "chars": len(combined),
        }
        print(f"  Got {len(source_text)} articles, {len(combined)} chars")

    final_text = '\n\n'.join(all_text)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_text)

    stats["total_chars"] = len(final_text)
    stats["total_lines"] = final_text.count('\n') + 1

    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n=== DONE ===")
    print(f"Saved {stats['total_chars']} chars to {output_file}")


if __name__ == "__main__":
    main()
