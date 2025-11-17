# Website Content Search Application

A full-stack application for searching through website content using semantic search with vector databases.

## Features

- **Frontend**: React with Vite
- **Backend**: FastAPI (Python)
- **Vector Database**: Weaviate for semantic search
- **HTML Parsing**: BeautifulSoup for extracting clean content
- **Tokenization**: BERT tokenizer for chunking content (max 500 tokens per chunk)
- **Semantic Search**: Sentence transformers for embeddings and similarity matching

## Project Structure

```
website-content-search/
├── src/                    # React frontend
│   ├── App.tsx            # Main search component
│   ├── App.css            # Component styles
│   ├── main.tsx           # Entry point
│   └── index.css          # Global styles
├── backend/                # FastAPI backend
│   └── main.py            # API endpoints
├── index.html             # HTML entry point
├── package.json           # Frontend dependencies
├── requirements.txt       # Backend dependencies
├── vite.config.ts         # Vite configuration
├── tsconfig.json          # TypeScript config
└── README.md              # This file
```

## Prerequisites

- Node.js 18+ and npm
- Python 3.9+
- Docker (for Weaviate)

## Setup Instructions

### 1. Setup Weaviate Vector Database

Weaviate is an open-source vector database used for semantic search. The application can work without Weaviate (using a fallback method), but Weaviate provides better performance and scalability.

#### Prerequisites for Weaviate

- **Docker Desktop** installed and running
  - Download: https://www.docker.com/products/docker-desktop/
  - For Windows: Install Docker Desktop for Windows
  - For macOS: Install Docker Desktop for Mac
  - For Linux: Install Docker Engine

#### Option A: Using Docker Compose (Recommended)

This is the easiest method and uses the provided `docker-compose.yml` file.

**Step 1: Verify Docker is Running**

```bash
# Check Docker version
docker --version

# Verify Docker is running
docker info
```

If Docker is not running, start Docker Desktop and wait for it to fully initialize (you'll see a whale icon in your system tray/menu bar).

**Step 2: Start Weaviate**

From the project root directory:

```bash
docker-compose up -d
```

The `-d` flag runs Weaviate in detached mode (in the background).

**Step 3: Verify Weaviate is Running**

```bash
# Check if the container is running
docker ps

# You should see a container named "weaviate" or "website-content-search-weaviate-1"
```

**Step 4: Test Weaviate Connection**

```bash
# Test Weaviate health endpoint
curl http://localhost:8080/v1/.well-known/ready

# Expected response: {"ready":true}
```

Or open in your browser: http://localhost:8080/v1/.well-known/ready

**Step 5: Verify Backend Connection**

When you start the backend server, you should see:
```
✓ Weaviate connected successfully!
```

If you see a warning instead, Weaviate may still be starting up. Wait a few seconds and restart the backend.

#### Option B: Using Docker Run (Alternative)

If you prefer not to use Docker Compose, you can run Weaviate directly:

```bash
docker run -d \
  --name weaviate \
  -p 8080:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH='/var/lib/weaviate' \
  -e DEFAULT_VECTORIZER_MODULE='none' \
  -e ENABLE_MODULES='' \
  -e CLUSTER_HOSTNAME='node1' \
  -v weaviate_data:/var/lib/weaviate \
  semitechnologies/weaviate:latest
```

**Note:** This creates a named volume `weaviate_data` to persist data. To use a specific path, replace `weaviate_data` with an absolute path like `/path/to/data`.

#### Option C: Weaviate Cloud Services

For production or if you prefer a managed service:

1. **Sign up**: Visit https://console.weaviate.io/
2. **Create cluster**: Sign up and create a free sandbox cluster
3. **Get credentials**: Copy your REST endpoint URL and API key
4. **Configure environment variable**:
   
   **Windows (PowerShell):**
   ```powershell
   $env:WEAVIATE_URL="https://your-cluster-url.weaviate.network"
   ```
   
   **Windows (CMD):**
   ```cmd
   set WEAVIATE_URL=https://your-cluster-url.weaviate.network
   ```
   
   **macOS/Linux:**
   ```bash
   export WEAVIATE_URL=https://your-cluster-url.weaviate.network
   ```

5. **Restart backend**: The backend will automatically connect to the cloud instance

#### Managing Weaviate

**Stop Weaviate:**
```bash
# Using Docker Compose
docker-compose down

# Using Docker Run
docker stop weaviate
```

**Start Weaviate (after stopping):**
```bash
# Using Docker Compose
docker-compose up -d

# Using Docker Run
docker start weaviate
```

**View Weaviate Logs:**
```bash
# Using Docker Compose
docker-compose logs -f weaviate

# Using Docker Run
docker logs -f weaviate
```

**Remove Weaviate (and data):**
```bash
# Using Docker Compose
docker-compose down -v

# Using Docker Run
docker stop weaviate
docker rm weaviate
docker volume rm weaviate_data
```

**Check Weaviate Status:**
```bash
# Check container status
docker ps -a | grep weaviate

# Check if Weaviate is ready
curl http://localhost:8080/v1/.well-known/ready
```

#### Troubleshooting Weaviate Setup

**Issue: Port 8080 already in use**

If port 8080 is already in use, you can change it:

1. Edit `docker-compose.yml` and change the port mapping:
   ```yaml
   ports:
     - "8081:8080"  # Change 8081 to any available port
   ```

2. Set the environment variable before starting backend:
   ```bash
   set WEAVIATE_URL=http://localhost:8081
   ```

**Issue: Docker Desktop not running**

- Make sure Docker Desktop is installed and running
- Look for the Docker whale icon in your system tray/menu bar
- Wait for Docker to fully start before running `docker-compose up -d`

**Issue: "Connection refused" error**

- Wait a few seconds after starting Weaviate - it takes time to initialize
- Check if Weaviate is running: `docker ps`
- Check Weaviate logs: `docker-compose logs weaviate`

**Issue: Backend shows "Weaviate not connected"**

- Verify Weaviate is running: `docker ps`
- Test Weaviate health: `curl http://localhost:8080/v1/.well-known/ready`
- Check if `WEAVIATE_URL` environment variable is set correctly
- Restart the backend server

**Issue: Permission denied (Linux)**

If you get permission errors on Linux:
```bash
sudo usermod -aG docker $USER
# Log out and log back in for changes to take effect
```

#### Weaviate Configuration Details

The `docker-compose.yml` file configures Weaviate with:
- **Port**: 8080 (default Weaviate port)
- **Authentication**: Anonymous access enabled (for local development)
- **Vectorizer**: None (we provide our own embeddings)
- **Persistence**: Data is stored in a Docker volume named `weaviate_data`
- **Modules**: No additional modules enabled (minimal setup)

**Note:** Weaviate is optional - the app works without it using a fallback in-memory semantic search method. However, Weaviate provides better performance for large websites and enables persistent storage of indexed content.

### 2. Backend Setup

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the backend server (from project root)
uvicorn backend.main:app --reload --port 8000
```

The backend will be available at `http://localhost:8000`

### 3. Frontend Setup

```bash
# Install dependencies
npm install

# Run the development server
npm run dev
```

The frontend will be available at `http://localhost:3000`

## Usage

1. Open `http://localhost:3000` in your browser
2. Enter a website URL (e.g., `https://smarter.codes`)
3. Enter a search query (e.g., `AI`)
4. Click "Search"
5. View the top 10 matching content chunks with relevance scores

## API Endpoints

### POST `/api/search`

Search for content in a website.

**Request Body:**
```json
{
  "url": "https://example.com",
  "query": "search term"
}
```

**Response:**
```json
[
  {
    "content": "Content chunk text...",
    "match_percentage": 95.5,
    "path": "/home",
    "chunk_index": 0
  }
]
```

### GET `/api/health`

Health check endpoint to verify API and Weaviate connection status.

## How It Works

1. **HTML Fetching**: The backend fetches HTML content from the provided URL
2. **Parsing**: BeautifulSoup extracts clean text, removing scripts, styles, and other non-content elements
3. **Tokenization**: Content is split into chunks of maximum 500 tokens using BERT tokenizer
4. **Indexing**: Chunks are embedded using sentence transformers and indexed in Weaviate
5. **Search**: Query is embedded and matched against indexed chunks using cosine similarity
6. **Ranking**: Results are sorted by relevance score and top 10 are returned

## Fallback Mode

If Weaviate is not available, the application falls back to in-memory semantic search using sentence transformers. This allows the application to work without a vector database, though it may be slower for large websites.

## Notes

- The application assumes static HTML content (no JavaScript rendering required)
- Chunks are limited to 500 tokens each for optimal search performance
- Relevance scores are calculated using cosine similarity between query and chunk embeddings
- The first time you search a URL, chunks are indexed in Weaviate for faster subsequent searches

## Troubleshooting

- **Weaviate Connection Error**: Make sure Weaviate is running on `http://localhost:8080` or update the `WEAVIATE_URL` environment variable
- **CORS Errors**: Ensure the backend CORS settings include your frontend URL
- **Model Download**: First run may take time to download transformer models (~400MB)

