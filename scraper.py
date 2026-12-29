import os
import re
import requests
from bs4 import BeautifulSoup

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
OUTPUT_PATH = os.path.join("data", "schemes.md")


def clean_text(text: str) -> str:
  text = text.replace("\xa0", " ")
  # Normalize whitespace inside text
  text = re.sub(r"[ \t]+", " ", text)
  # Add space where words got glued across inline tags (e.g., "bythem" stays, "itsbenefits" avoided by separator=" ")
  return text.strip()


def scrape_to_clean_markdown(url: str, output_path: str) -> None:
  print(f"Fetching {url} ...")
  headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
  response = requests.get(url, headers=headers, timeout=30)
  response.raise_for_status()
  response.encoding = response.apparent_encoding or "utf-8"

  soup = BeautifulSoup(response.text, "html.parser")

  # Remove boilerplate
  for tag in soup(["script", "style", "noscript", "meta", "link", "iframe"]):
    tag.decompose()

  lines = []
  # Walk through block-level / table-row elements cleanly instead of flattening nested tables
  for tr in soup.find_all("tr"):
    # Skip layout wrapper rows that contain nested tables
    if tr.find("table"):
      continue

    cells = [
        clean_text(td.get_text(separator=" ", strip=True))
        for td in tr.find_all(["td", "th"], recursive=False)
    ]
    cells = [c for c in cells if c]  # drop empty cells

    if not cells:
      continue

    # Single-cell rows are usually section/scheme headings
    if len(cells) == 1:
      heading = cells[0]
      if any(
          k in heading.lower()
          for k in ["state level", "central schemes", "agriculture schemes"]
      ):
        lines.append(f"\n## {heading}\n")
      else:
        lines.append(f"\n### {heading}\n")
    # Multi-cell rows are usually: Welfare Scheme | Eligibility | Officer
    elif len(cells) == 3:
      # Skip repeated table header rows
      if "welfare scheme" in cells[0].lower() and "eligibility" in cells[1].lower():
        continue
      lines.append(
          f"- **Benefits / Components:** {cells[0]}\n"
          f"- **Eligibility & Conditions:** {cells[1]}\n"
          f"- **Officer to Contact:** {cells[2]}\n"
      )
    else:
      lines.append(" | ".join(cells))

  # Final cleanup of excessive blank lines
  cleaned = "\n".join(lines)
  cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  with open(output_path, "w", encoding="utf-8") as f:
    f.write(cleaned + "\n")

  print(f"Saved clean Markdown to {output_path} ({len(cleaned):,} characters)")


if __name__ == "__main__":
  scrape_to_clean_markdown(URL, OUTPUT_PATH)