import requests
import networkx as nx
import matplotlib.pyplot as plt

# ==============================
# CONFIGURATION
# ==============================
API_KEY = "22AIxqVrLv8C2oIdUKNZw9BR5d4GtLW72TYZjzBm"  # <-- replace with your Semantic Scholar API key
BASE_URL = "https://api.semanticscholar.org/graph/v1"

HEADERS = {
    "x-api-key": API_KEY,
    "Content-Type": "application/json"
}

# ==============================
# HELPER FUNCTION
# ==============================
def api_get(endpoint, params=None):
    """Helper to call the Semantic Scholar API safely."""
    url = f"{BASE_URL}/{endpoint}"
    response = requests.get(url, headers=HEADERS, params=params)
    if response.status_code != 200:
        print(f"❌ Error {response.status_code}: {response.text}")
        return None
    return response.json()

# ==============================
# CORE API FUNCTIONS
# ==============================
def search_papers(query, limit=5):
    """Search for papers by keyword."""
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,year,authors,citationCount,url,paperId"
    }
    data = api_get("paper/search", params)
    if not data:
        return []
    return data.get("data", [])

def get_paper(paper_id):
    """Fetch detailed info for a specific paper by ID or DOI."""
    fields = "title,abstract,year,authors,citationCount,referenceCount,references,citations,url"
    return api_get(f"paper/{paper_id}", {"fields": fields})

def get_author(author_id):
    """Fetch info for a specific author."""
    fields = "name,affiliations,hIndex,paperCount,citationCount,papers.title,papers.paperId"
    return api_get(f"author/{author_id}", {"fields": fields})

def get_related_papers(paper_id, limit=5):
    """Get related paper recommendations."""
    params = {"limit": limit}
    return api_get(f"recommendations/v1/papers/forpaper/{paper_id}", params)

# ==============================
# GRAPH BUILDING FUNCTIONS
# ==============================
def build_citation_graph(paper_id, depth=1):
    """
    Build a small citation graph around a paper.
    depth=1 -> only direct citations and references
    depth=2 -> expands further (can get large and hit API limits)
    """
    G = nx.DiGraph()
    visited = set()

    def add_paper(pid, d):
        if pid in visited or d > depth:
            return
        visited.add(pid)

        paper = get_paper(pid)
        if not paper:
            return

        title = paper.get("title", pid)
        G.add_node(pid, label=title)

        # --- Citations ---
        citations = paper.get("citations") or []
        for c in citations[:5]:  # limit expansion for speed/safety
            cid = c.get("paperId")
            if cid:
                G.add_node(cid, label=c.get("title", ""))
                G.add_edge(cid, pid)  # citation -> paper
                add_paper(cid, d + 1)

        # --- References ---
        references = paper.get("references") or []
        for r in references[:5]:
            rid = r.get("paperId")
            if rid:
                G.add_node(rid, label=r.get("title", ""))
                G.add_edge(pid, rid)  # paper -> reference
                add_paper(rid, d + 1)

    add_paper(paper_id, 0)
    return G

def visualize_graph(G):
    """Visualize the citation network."""
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, k=0.3, iterations=50)
    nx.draw(G, pos, with_labels=False, node_size=800, node_color="skyblue", arrows=True)
    nx.draw_networkx_labels(G, pos, labels=nx.get_node_attributes(G, 'label'), font_size=8)
    plt.title("📚 Citation Network", fontsize=14)
    plt.axis("off")
    plt.show()

# ==============================
# MAIN SCRIPT
# ==============================
if __name__ == "__main__":
    print("🔍 Searching for papers about 'Graph Neural Networks'...")
    papers = search_papers("Graph Neural Networks", limit=3)

    if not papers:
        print("No papers found. Check your API key or network connection.")
        exit()

    # Display paper summaries
    for i, p in enumerate(papers, 1):
        print(f"\n[{i}] {p['title']} ({p.get('year', 'N/A')})")
        print(f"Authors: {[a['name'] for a in p.get('authors', [])]}")
        print(f"Citations: {p.get('citationCount', 0)}")
        print(f"URL: {p.get('url', '')}")
        abstract = p.get('abstract') or "No abstract available."
        print(f"Abstract: {abstract[:200]}...")

    # Build and visualize network for first paper
    paper_id = papers[0]["paperId"]
    print(f"\n📚 Building citation network for: {papers[0]['title']}")
    graph = build_citation_graph(paper_id, depth=1)
    print(f"✅ Graph built with {len(graph.nodes)} nodes and {len(graph.edges)} edges.")
    visualize_graph(graph)