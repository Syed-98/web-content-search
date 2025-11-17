import { useState } from 'react';
import axios from 'axios';
import './App.css';

interface SearchResult {
  content: string;
  match_percentage: number;
  path: string;
  chunk_index: number;
}

function App() {
  const [url, setUrl] = useState('https://smarter.codes');
  const [query, setQuery] = useState('AI');
  const [results, setResults] = useState<SearchResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResults([]);

    try {
      const response = await axios.post<SearchResult[]>('http://localhost:8000/api/search', {
        url,
        query,
      });
      setResults(response.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'An error occurred while searching');
      console.error('Search error:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="header">
        <h1>Website Content Search</h1>
        <p className="subtitle">Search through website content with precision</p>
      </div>

      <form onSubmit={handleSearch} className="search-form">
        <div className="input-group">
          <span className="input-icon">🌐</span>
          <input
            type="url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="https://example.com"
            className="input-field"
            required
          />
        </div>

        <div className="input-group">
          <span className="input-icon">🔍</span>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter your search query"
            className="input-field"
            required
          />
          <button type="submit" className="search-button" disabled={loading}>
            {loading ? 'Searching...' : 'Search'}
          </button>
        </div>
      </form>

      {error && (
        <div className="error-message">
          {error}
        </div>
      )}

      {results.length > 0 && (
        <div className="results-section">
          <h2>Search Results</h2>
          <div className="results-list">
            {results.map((result, index) => (
              <div key={index} className="result-card">
                <div className="result-header">
                  <span className="match-badge" style={{
                    backgroundColor: result.match_percentage >= 80 ? '#4caf50' : 
                                   result.match_percentage >= 50 ? '#ff9800' : '#f44336'
                  }}>
                    {result.match_percentage.toFixed(0)}% match
                  </span>
                </div>
                <p className="result-content">
                  {result.content.length > 500 
                    ? `${result.content.substring(0, 500)}...` 
                    : result.content}
                </p>
                <div className="result-footer">
                  <span className="result-path">Path: {result.path}</span>
                  <details className="html-viewer">
                    <summary className="html-link">
                      &lt;&gt; View HTML
                    </summary>
                    <pre className="html-content">
                      {result.content}
                    </pre>
                  </details>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;

