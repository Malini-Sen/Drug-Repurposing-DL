"""
Fetch a paper's title, journal, year and abstract from PubMed by PMID.

Uses NCBI E-utilities (free). No extra packages needed.

Usage:
    python pubmed_fetch.py 12345678
    python pubmed_fetch.py 12345678 23456789 --email you@example.com
    python pubmed_fetch.py 12345678 --api-key YOUR_NCBI_KEY   # optional, higher rate limit
"""
import argparse
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def fetch_xml(pmids, email=None, api_key=None, tool="aact_negatives"):
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": tool}
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key
    url = EFETCH + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": f"{tool}/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def text_of(el):
    """All text inside an element, including inline tags like <i> or <sub>."""
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_articles(xml_bytes):
    root = ET.fromstring(xml_bytes)
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = text_of(art.find(".//MedlineCitation/PMID"))
        title = text_of(art.find(".//Article/ArticleTitle"))
        journal = text_of(art.find(".//Article/Journal/Title"))
        year = (text_of(art.find(".//Article/Journal/JournalIssue/PubDate/Year"))
                or text_of(art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")))
        parts = []
        for ab in art.findall(".//Article/Abstract/AbstractText"):
            label = ab.get("Label")
            body = text_of(ab)
            parts.append(f"{label}: {body}" if label else body)
        doi = ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = text_of(aid)
        out.append({"pmid": pmid, "title": title, "journal": journal, "year": year,
                    "doi": doi, "abstract": "\n".join(parts)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pmids", nargs="+", help="one or more PubMed IDs")
    ap.add_argument("--email", help="your email (NCBI asks for it)")
    ap.add_argument("--api-key", help="optional NCBI API key")
    args = ap.parse_args()

    try:
        xml_bytes = fetch_xml(args.pmids, args.email, args.api_key)
    except urllib.error.HTTPError as e:
        sys.exit(f"NCBI returned an error: HTTP {e.code} {e.reason}")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach NCBI: {e.reason}")
    time.sleep(0.34)  # stay under 3 requests/second without an API key

    papers = parse_articles(xml_bytes)
    if not papers:
        sys.exit("No papers returned. Check the PMIDs.")
    for p in papers:
        print("=" * 70)
        print(f"PMID {p['pmid']}  |  {p['journal']}  |  {p['year']}  |  doi: {p['doi'] or 'n/a'}")
        print(p["title"])
        print("-" * 70)
        print(p["abstract"] or "(no abstract available)")
    print("=" * 70)


if __name__ == "__main__":
    main()