"""
Client wrapper for ArXiv API.
Retrieves open-access preprint papers and metadata.
"""
import logging
import xml.etree.ElementTree as ET
from typing import Dict, Any, List
import httpx

logger = logging.getLogger(__name__)


class ArXivClient:
    """
    Handles API communication with arXiv using search API and standard XML parser.
    """
    def search_papers(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search for preprint papers on arXiv.
        """
        if not query.strip():
            return []

        # ArXiv API expects search query in a specific format
        # We clean the query and make it a general search
        clean_query = query.replace('"', '').strip()
        url = "https://export.arxiv.org/api/query"
        params = {
            "search_query": f"all:{clean_query}",
            "start": 0,
            "max_results": limit
        }

        try:
            response = httpx.get(url, params=params, follow_redirects=True, timeout=15.0)

            response.raise_for_status()
            
            # Parse XML response
            root = ET.fromstring(response.content)
            namespaces = {
                'atom': 'http://www.w3.org/2005/Atom',
                'arxiv': 'http://arxiv.org/schemas/atom'
            }
            
            papers = []
            for entry in root.findall('atom:entry', namespaces):
                # Extract ID
                id_elem = entry.find('atom:id', namespaces)
                id_url = id_elem.text.strip() if id_elem is not None else ""
                # arXiv ID is typically the last part of the URL (e.g., "2103.12345v1")
                arxiv_id = id_url.split('/abs/')[-1] if '/abs/' in id_url else id_url.split('/')[-1]
                
                # Extract Title
                title_elem = entry.find('atom:title', namespaces)
                title = " ".join(title_elem.text.split()) if title_elem is not None and title_elem.text else "Untitled"
                
                # Extract Abstract
                summary_elem = entry.find('atom:summary', namespaces)
                abstract = " ".join(summary_elem.text.split()) if summary_elem is not None and summary_elem.text else ""
                
                # Extract Published Year
                published_elem = entry.find('atom:published', namespaces)
                year = None
                if published_elem is not None and published_elem.text:
                    try:
                        year = int(published_elem.text[:4])
                    except ValueError:
                        pass
                
                # Extract Authors
                authors = []
                for author in entry.findall('atom:author', namespaces):
                    name_elem = author.find('atom:name', namespaces)
                    if name_elem is not None and name_elem.text:
                        authors.append({"name": name_elem.text.strip()})
                
                # Extract URLs
                url = id_url
                fulltext_pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None
                for link in entry.findall('atom:link', namespaces):
                    rel = link.attrib.get('rel')
                    link_type = link.attrib.get('type')
                    href = link.attrib.get('href')
                    
                    if link_type == 'application/pdf' or link.attrib.get('title') == 'pdf':
                        if href:
                            fulltext_pdf_url = href
                    elif rel == 'alternate' or link_type == 'text/html':
                        if href:
                            url = href
                
                # Extract DOI if present
                doi_elem = entry.find('arxiv:doi', namespaces)
                doi = doi_elem.text.strip() if doi_elem is not None and doi_elem.text else None
                
                papers.append({
                    "id": arxiv_id,
                    "doi": doi,
                    "title": title,
                    "authors": authors,
                    "abstract": abstract,
                    "venue": "arXiv",
                    "year": year,
                    "url": url,
                    "fulltext_pdf_url": fulltext_pdf_url,
                    "source": "ARXIV"
                })
                
            return papers
            
        except Exception as e:
            logger.error(f"Error fetching papers from arXiv: {e}")
            return []

    def download_pdf(self, arxiv_id: str, output_path: str) -> bool:
        """
        Downloads a full-text PDF for the given arXiv ID.
        """
        if not arxiv_id:
            return False
            
        # Clean arxiv_id if it's a URL
        clean_id = arxiv_id.split('/abs/')[-1] if '/abs/' in arxiv_id else arxiv_id.split('/')[-1]
        clean_id = clean_id.replace('.pdf', '')
        
        pdf_url = f"https://arxiv.org/pdf/{clean_id}.pdf"
        try:
            response = httpx.get(pdf_url, follow_redirects=True, timeout=30.0)
            if response.status_code == 200:
                with open(output_path, "wb") as f:
                    f.write(response.content)
                return True
            else:
                logger.error(f"Failed to download PDF from {pdf_url}: HTTP {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Error downloading PDF for arXiv ID {clean_id}: {e}")
            return False

