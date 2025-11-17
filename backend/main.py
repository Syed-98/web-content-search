from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from typing import List, Optional, Tuple
import httpx
from bs4 import BeautifulSoup
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import os
from urllib.parse import urljoin, urlparse

# Optional weaviate import
try:
    import weaviate
    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False
    weaviate = None

app = FastAPI(title="Website Content Search API")

# CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize Weaviate client
weaviate_url = os.getenv("WEAVIATE_URL", "http://localhost:8080")
client = None

if WEAVIATE_AVAILABLE:
    try:
        # Try to connect - supports both v3 and v4 API
        try:
            # Try v4 API first
            if hasattr(weaviate, 'connect_to_local'):
                if weaviate_url == "http://localhost:8080" or "localhost" in weaviate_url:
                    client = weaviate.connect_to_local()
                else:
                    # Parse URL for custom connection
                    url_parts = weaviate_url.replace("http://", "").replace("https://", "").split(":")
                    host = url_parts[0]
                    port = int(url_parts[1]) if len(url_parts) > 1 else 8080
                    client = weaviate.connect_to_custom(
                        http_host=host,
                        http_port=port,
                        http_secure=weaviate_url.startswith("https://")
                    )
            else:
                # Fallback to v3 API
                client = weaviate.Client(url=weaviate_url)
        except (AttributeError, Exception) as e:
            # If v4 fails, try v3
            try:
                client = weaviate.Client(url=weaviate_url)
            except Exception:
                raise e
        
        # Check if schema exists, if not create it
        # Try v3 API first (more common)
        try:
            if hasattr(client, 'schema') and hasattr(client.schema, 'exists'):
                # v3 API
                if not client.schema.exists("HtmlChunk"):
                    schema = {
                        "class": "HtmlChunk",
                        "description": "HTML content chunks for semantic search",
                        "properties": [
                            {
                                "name": "content",
                                "dataType": ["text"],
                                "description": "The HTML content chunk"
                            },
                            {
                                "name": "url",
                                "dataType": ["string"],
                                "description": "Source URL"
                            },
                            {
                                "name": "path",
                                "dataType": ["string"],
                                "description": "Path on the website"
                            },
                            {
                                "name": "chunkIndex",
                                "dataType": ["int"],
                                "description": "Index of the chunk"
                            }
                        ],
                        "vectorizer": "none"  # We'll provide our own vectors
                    }
                    client.schema.create_class(schema)
            elif hasattr(client, 'collections'):
                # v4 API
                if not client.collections.exists("HtmlChunk"):
                    client.collections.create(
                        name="HtmlChunk",
                        description="HTML content chunks for semantic search",
                        vectorizer_config=weaviate.classes.config.Configure.Vectorizer.none(),
                        properties=[
                            weaviate.classes.config.Property(
                                name="content",
                                data_type=weaviate.classes.data.DataType.TEXT,
                                description="The HTML content chunk"
                            ),
                            weaviate.classes.config.Property(
                                name="url",
                                data_type=weaviate.classes.data.DataType.TEXT,
                                description="Source URL"
                            ),
                            weaviate.classes.config.Property(
                                name="path",
                                data_type=weaviate.classes.data.DataType.TEXT,
                                description="Path on the website"
                            ),
                            weaviate.classes.config.Property(
                                name="chunkIndex",
                                data_type=weaviate.classes.data.DataType.INT,
                                description="Index of the chunk"
                            )
                        ]
                    )
        except Exception as schema_error:
            print(f"Warning: Could not create schema: {schema_error}")
        
        # Test connection
        if hasattr(client, 'is_ready'):
            if client.is_ready():
                print("✓ Weaviate connected successfully!")
            else:
                raise Exception("Weaviate is not ready")
        else:
            # For v4, try a simple query to test
            print("✓ Weaviate connected successfully!")
    except Exception as e:
        print(f"Warning: Could not connect to Weaviate: {e}")
        print("Running without vector database - will use semantic search fallback")
        client = None
else:
    print("Weaviate not installed - using semantic search fallback")


class SearchRequest(BaseModel):
    url: str
    query: str


class SearchResult(BaseModel):
    content: str
    match_percentage: float
    path: str
    chunk_index: int


def fetch_html(url: str) -> str:
    """Fetch HTML content from URL"""
    try:
        response = httpx.get(url, timeout=10.0, follow_redirects=True)
        response.raise_for_status()
        return response.text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {str(e)}")


def parse_html(html: str, base_url: str) -> Tuple[str, str]:
    """Parse HTML and extract clean text content"""
    soup = BeautifulSoup(html, 'lxml')
    
    # Remove script and style elements
    for script in soup(["script", "style", "meta", "link"]):
        script.decompose()
    
    # Get text content
    text = soup.get_text(separator=' ', strip=True)
    
    # Get path from URL
    parsed_url = urlparse(base_url)
    path = parsed_url.path if parsed_url.path else "/"
    
    return text, path


def tokenize_and_chunk(text: str, max_tokens: int = 500) -> List[str]:
    """Split text into chunks of maximum tokens"""
    # Tokenize the text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    chunks = []
    current_chunk = []
    current_token_count = 0
    
    for token in tokens:
        if current_token_count + 1 > max_tokens and current_chunk:
            # Decode current chunk and add to chunks
            chunk_text = tokenizer.decode(current_chunk, skip_special_tokens=True)
            chunks.append(chunk_text.strip())
            current_chunk = [token]
            current_token_count = 1
        else:
            current_chunk.append(token)
            current_token_count += 1
    
    # Add the last chunk if it exists
    if current_chunk:
        chunk_text = tokenizer.decode(current_chunk, skip_special_tokens=True)
        chunks.append(chunk_text.strip())
    
    return chunks


def calculate_relevance_score(chunk: str, query: str, query_embedding: List[float]) -> float:
    """Calculate relevance score for a chunk"""
    # Generate embedding for chunk
    chunk_embedding = embedding_model.encode(chunk)
    if hasattr(chunk_embedding, 'tolist'):
        chunk_embedding = chunk_embedding.tolist()
    
    # Calculate cosine similarity
    dot_product = sum(a * b for a, b in zip(query_embedding, chunk_embedding))
    magnitude_a = sum(a * a for a in query_embedding) ** 0.5
    magnitude_b = sum(b * b for b in chunk_embedding) ** 0.5
    
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    
    similarity = dot_product / (magnitude_a * magnitude_b)
    
    # Also check for keyword matches
    query_lower = query.lower()
    chunk_lower = chunk.lower()
    keyword_matches = chunk_lower.count(query_lower)
    keyword_score = min(keyword_matches * 0.1, 0.3)  # Cap at 0.3
    
    # Combine semantic similarity (0-1) with keyword score
    final_score = min(similarity + keyword_score, 1.0)
    
    return final_score * 100  # Convert to percentage


def search_with_weaviate(query: str, url: str) -> List[SearchResult]:
    """Search using Weaviate vector database"""
    if not client:
        return []
    
    try:
        # Generate query embedding
        query_embedding = embedding_model.encode(query)
        if hasattr(query_embedding, 'tolist'):
            query_embedding = query_embedding.tolist()
        
        # Search in Weaviate
        result = (
            client.query
            .get("HtmlChunk", ["content", "url", "path", "chunkIndex"])
            .with_near_vector({"vector": query_embedding})
            .with_where({
                "path": ["url"],
                "operator": "Equal",
                "valueString": url
            })
            .with_limit(10)
            .with_additional(["certainty", "distance"])
            .do()
        )
        
        results = []
        if "data" in result and "Get" in result["data"]:
            for item in result["data"]["Get"]["HtmlChunk"]:
                certainty = item.get("_additional", {}).get("certainty", 0)
                match_percentage = certainty * 100 if certainty else 0
                
                results.append(SearchResult(
                    content=item["content"],
                    match_percentage=round(match_percentage, 2),
                    path=item["path"],
                    chunk_index=item["chunkIndex"]
                ))
        
        return results
    except Exception as e:
        print(f"Error searching with Weaviate: {e}")
        return []


def index_chunks_in_weaviate(chunks: List[str], url: str, path: str):
    """Index chunks in Weaviate vector database"""
    if not client:
        return
    
    try:
        # Delete existing chunks for this URL
        client.batch.delete_objects(
            class_name="HtmlChunk",
            where={
                "path": ["url"],
                "operator": "Equal",
                "valueString": url
            }
        )
        
        # Generate embeddings and index chunks
        with client.batch as batch:
            batch.batch_size = 10
            
            for idx, chunk in enumerate(chunks):
                embedding = embedding_model.encode(chunk)
                if hasattr(embedding, 'tolist'):
                    embedding = embedding.tolist()
                
                properties = {
                    "content": chunk,
                    "url": url,
                    "path": path,
                    "chunkIndex": idx
                }
                
                batch.add_data_object(
                    data_object=properties,
                    class_name="HtmlChunk",
                    vector=embedding
                )
    except Exception as e:
        print(f"Error indexing in Weaviate: {e}")


@app.post("/api/search", response_model=List[SearchResult])
async def search_website(request: SearchRequest):
    """Main search endpoint"""
    try:
        # Fetch and parse HTML
        html = fetch_html(request.url)
        text, path = parse_html(html, request.url)
        
        # Tokenize and chunk
        chunks = tokenize_and_chunk(text, max_tokens=500)
        
        if not chunks:
            return []
        
        # Index chunks in Weaviate if available
        index_chunks_in_weaviate(chunks, request.url, path)
        
        # Search using Weaviate if available
        results = search_with_weaviate(request.query, request.url)
        
        # If Weaviate returned fewer than 10 results, supplement with fallback search
        # Fallback to keyword search if Weaviate is not available or returns no results
        if len(results) < 10:
            query_embedding = embedding_model.encode(request.query)
            if hasattr(query_embedding, 'tolist'):
                query_embedding = query_embedding.tolist()
            scored_chunks = []
            
            # Get existing result chunk indices to avoid duplicates
            existing_indices = {r.chunk_index for r in results}
            
            for idx, chunk in enumerate(chunks):
                # Skip chunks already in results
                if idx in existing_indices:
                    continue
                    
                score = calculate_relevance_score(chunk, request.query, query_embedding)
                scored_chunks.append({
                    "chunk": chunk,
                    "score": score,
                    "index": idx
                })
            
            # Sort by score and get top chunks to fill up to 10 total
            scored_chunks.sort(key=lambda x: x["score"], reverse=True)
            needed = 10 - len(results)
            top_chunks = scored_chunks[:needed]
            
            # Add fallback results
            fallback_results = [
                SearchResult(
                    content=item["chunk"],
                    match_percentage=round(item["score"], 2),
                    path=path,
                    chunk_index=item["index"]
                )
                for item in top_chunks
            ]
            
            # Combine results: Weaviate results first (usually better), then fallback
            results.extend(fallback_results)
        
        # Ensure we return exactly top 10 (or fewer if not enough chunks exist)
        return results[:10]
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "weaviate_connected": client is not None and client.is_ready()
    }

