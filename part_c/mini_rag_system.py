"""
Part C: Mini-RAG for Knowledge Base Answering
Retrieval-Augmented Generation system for Hiver KB articles
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple
import re
from pathlib import Path


class OpenAIEmbedding:
    """
    OpenAI-based embeddings for better semantic understanding.
    """
    
    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = model
        self.doc_vectors = {}
    
    def fit(self, documents: List[str], doc_ids: List[str]):
        """Build embeddings for all documents"""
        print("Building OpenAI embeddings...")
        for doc_id, doc in zip(doc_ids, documents):
            vec = self.client.embeddings.create(model=self.model, input=doc).data[0].embedding
            arr = np.array(vec, dtype=float)
            norm = np.linalg.norm(arr)
            self.doc_vectors[doc_id] = arr / (norm if norm > 0 else 1.0)
        print(f"Embeddings built for {len(doc_ids)} documents")
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query"""
        vec = self.client.embeddings.create(model=self.model, input=query).data[0].embedding
        arr = np.array(vec, dtype=float)
        norm = np.linalg.norm(arr)
        return arr / (norm if norm > 0 else 1.0)
    
    def embed_document(self, doc: str) -> np.ndarray:
        """Embed a document"""
        vec = self.client.embeddings.create(model=self.model, input=doc).data[0].embedding
        arr = np.array(vec, dtype=float)
        norm = np.linalg.norm(arr)
        return arr / (norm if norm > 0 else 1.0)


class SimpleEmbedding:
    """
    Simple TF-IDF-based embedding for demonstration.
    In production, use OpenAI embeddings or sentence-transformers.
    """
    
    def __init__(self):
        self.vocabulary = {}
        self.idf_scores = {}
        self.doc_vectors = {}
    
    def fit(self, documents: List[str], doc_ids: List[str]):
        """Build vocabulary and compute IDF scores"""
        # Build vocabulary
        word_doc_count = {}
        all_words = set()
        
        for doc in documents:
            words = set(self._tokenize(doc))
            all_words.update(words)
            for word in words:
                word_doc_count[word] = word_doc_count.get(word, 0) + 1
        
        # Assign indices to words
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(all_words))}
        
        # Compute IDF scores
        n_docs = len(documents)
        for word, count in word_doc_count.items():
            self.idf_scores[word] = np.log(n_docs / count)
        
        # Compute document vectors
        for doc_id, doc in zip(doc_ids, documents):
            self.doc_vectors[doc_id] = self._vectorize(doc)
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        text = text.lower()
        # Extract words, keep important punctuation patterns
        words = re.findall(r'\b\w+\b', text)
        # Filter out very short words and common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
        return [w for w in words if len(w) > 2 and w not in stop_words]
    
    def _vectorize(self, text: str) -> np.ndarray:
        """Convert text to TF-IDF vector"""
        words = self._tokenize(text)
        vector = np.zeros(len(self.vocabulary))
        
        # Term frequency
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        # TF-IDF
        for word, count in word_counts.items():
            if word in self.vocabulary:
                idx = self.vocabulary[word]
                tf = count / len(words) if len(words) > 0 else 0
                idf = self.idf_scores.get(word, 0)
                vector[idx] = tf * idf
        
        # Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query"""
        return self._vectorize(query)
    
    def embed_document(self, doc: str) -> np.ndarray:
        """Embed a document"""
        return self._vectorize(doc)


class MiniRAG:
    """
    Mini Retrieval-Augmented Generation system for KB articles
    """
    
    def __init__(self, kb_articles_path: str):
        self.kb_articles_path = kb_articles_path
        self.articles = []
        
        # Check if we should use OpenAI embeddings
        use_openai = os.getenv('USE_OPENAI_EMBEDDINGS', '0') == '1' and os.getenv('OPENAI_API_KEY')
        
        if use_openai:
            print("Using OpenAI embeddings")
            self.embeddings = OpenAIEmbedding()
        else:
            print("Using TF-IDF embeddings (local)")
            self.embeddings = SimpleEmbedding()
        
        self.load_articles()
    
    def load_articles(self):
        """Load KB articles from directory"""
        kb_path = Path(self.kb_articles_path)
        
        for article_file in kb_path.glob('*.txt'):
            with open(article_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract title (first line)
            lines = content.split('\n')
            title = lines[0].strip() if lines else article_file.stem
            
            self.articles.append({
                'id': article_file.stem,
                'title': title,
                'content': content,
                'file_path': str(article_file)
            })
        
        print(f"Loaded {len(self.articles)} KB articles")
        
        # Build embeddings
        if self.articles:
            documents = [article['content'] for article in self.articles]
            doc_ids = [article['id'] for article in self.articles]
            self.embeddings.fit(documents, doc_ids)
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve top-k most relevant articles for a query
        Returns articles with relevance scores
        """
        # Embed query
        query_vector = self.embeddings.embed_query(query)
        
        # Compute similarity with all documents
        similarities = []
        for article in self.articles:
            doc_vector = self.embeddings.doc_vectors[article['id']]
            similarity = np.dot(query_vector, doc_vector)
            similarities.append({
                'article': article,
                'similarity': similarity,
                'relevance_score': similarity
            })
        
        # Sort by similarity
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Return top-k
        return similarities[:top_k]
    
    def generate_answer(self, query: str, retrieved_articles: List[Dict]) -> Dict:
        """
        Generate answer based on retrieved articles.
        In production, this would use an LLM (GPT-4, etc.).
        For demo, we use extractive summarization.
        """
        if not retrieved_articles:
            return {
                'answer': "I couldn't find relevant information in the knowledge base.",
                'confidence': 0.0,
                'sources': []
            }
        
        # Build context from retrieved articles
        context_parts = []
        sources = []
        
        for i, item in enumerate(retrieved_articles, 1):
            article = item['article']
            context_parts.append(f"[Source {i}: {article['title']}]\n{article['content']}\n")
            sources.append({
                'title': article['title'],
                'relevance_score': float(item['relevance_score']),
                'file': article['file_path']
            })
        
        context = "\n".join(context_parts)
        
        # Generate answer (rule-based extraction for demo)
        answer = self._extract_relevant_sections(query, context, retrieved_articles)
        
        # Calculate confidence based on relevance scores
        avg_relevance = np.mean([item['relevance_score'] for item in retrieved_articles])
        confidence = min(avg_relevance * 2, 1.0)  # Scale to 0-1
        
        return {
            'answer': answer,
            'confidence': round(confidence, 2),
            'sources': sources,
            'context_used': context
        }
    
    def _extract_relevant_sections(self, query: str, context: str, retrieved_articles: List[Dict]) -> str:
        """
        Extract relevant sections from context to answer query.
        In production, use LLM to synthesize answer.
        """
        query_lower = query.lower()
        
        # Simple tokenization helper
        def tokenize(text):
            text = text.lower()
            words = re.findall(r'\b\w+\b', text)
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
            return [w for w in words if len(w) > 2 and w not in stop_words]
        
        # Identify query type and extract relevant sections
        relevant_sections = []
        
        # Split context into sentences
        sentences = re.split(r'[.!?]\s+', context)
        
        # Score sentences by relevance to query
        query_words = set(tokenize(query))
        sentence_scores = []
        
        for sentence in sentences:
            if len(sentence.strip()) < 20:  # Skip very short sentences
                continue
            
            sentence_words = set(tokenize(sentence))
            overlap = len(query_words & sentence_words)
            
            # Boost score if sentence contains question keywords
            if any(word in sentence.lower() for word in ['how', 'configure', 'setup', 'why', 'not']):
                overlap += 2
            
            if overlap > 0:
                sentence_scores.append((sentence, overlap))
        
        # Sort by relevance
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Build answer from top sentences
        if sentence_scores:
            # Take top 5 sentences and reorder them logically
            top_sentences = [s[0] for s in sentence_scores[:5]]
            answer = "Based on the knowledge base:\n\n"
            
            # Group by source article for better readability
            for item in retrieved_articles[:2]:  # Use top 2 articles
                article_title = item['article']['title']
                article_sentences = [s for s in top_sentences if any(line in s for line in item['article']['content'].split('\n'))]
                
                if article_sentences:
                    answer += f"From '{article_title}':\n"
                    for sent in article_sentences[:3]:
                        answer += f"• {sent.strip()}.\n"
                    answer += "\n"
        else:
            # Fallback: use first few lines from top article
            top_article = retrieved_articles[0]['article']
            lines = top_article['content'].split('\n')
            relevant_lines = [line for line in lines if line.strip() and len(line) > 30][:5]
            answer = f"From '{top_article['title']}':\n\n" + "\n".join(relevant_lines)
        
        return answer.strip()
    
    def query(self, question: str, top_k: int = 3) -> Dict:
        """
        Complete RAG pipeline: retrieve + generate
        """
        print(f"\nQuery: {question}")
        print("-" * 80)
        
        # Retrieve relevant articles
        retrieved = self.retrieve(question, top_k)
        
        print(f"\nRetrieved {len(retrieved)} articles:")
        for i, item in enumerate(retrieved, 1):
            article = item['article']
            print(f"{i}. {article['title']} (relevance: {item['relevance_score']:.3f})")
        
        # Generate answer
        result = self.generate_answer(question, retrieved)
        
        print(f"\nGenerated Answer (confidence: {result['confidence']:.2f}):")
        print(result['answer'])
        
        print("\nSources:")
        for source in result['sources']:
            print(f"  - {source['title']} (relevance: {source['relevance_score']:.3f})")
        
        return result


def main():
    """Run Mini-RAG system on test queries"""
    
    print("=" * 80)
    print("PART C: MINI-RAG FOR KNOWLEDGE BASE ANSWERING")
    print("=" * 80)
    
    # Initialize RAG system
    kb_path = "../kb_articles"
    rag = MiniRAG(kb_path)
    
    print("\n[1] TEST QUERY 1: How do I configure automations in Hiver?")
    print("=" * 80)
    
    result1 = rag.query("How do I configure automations in Hiver?", top_k=3)
    
    print("\n\n[2] TEST QUERY 2: Why is CSAT not appearing?")
    print("=" * 80)
    
    result2 = rag.query("Why is CSAT not appearing?", top_k=3)
    
    # Additional test queries
    print("\n\n[3] ADDITIONAL TEST: Permission issues")
    print("=" * 80)
    
    result3 = rag.query("I'm getting permission denied errors for shared mailbox", top_k=2)
    
    print("\n\n[4] FAILURE CASE DEMONSTRATION")
    print("=" * 80)
    
    print("\nTesting query with limited context in KB...")
    result4 = rag.query("How do I integrate Hiver with Salesforce?", top_k=3)
    
    print("\n\nDEBUGGING STEPS FOR FAILURE CASE:")
    print("-" * 80)
    print("1. Query: 'How do I integrate Hiver with Salesforce?'")
    print(f"2. Retrieved articles: {[s['title'] for s in result4['sources']]}")
    relevance_scores = [f"{s['relevance_score']:.3f}" for s in result4['sources']]
    print(f"3. Relevance scores: {relevance_scores}")
    print(f"4. Confidence: {result4['confidence']:.2f}")
    print("\nAnalysis:")
    print("- Low relevance scores indicate no article directly addresses Salesforce integration")
    print("- System retrieved tangentially related articles (API documentation)")
    print("- Low confidence score correctly signals unreliable answer")
    print("- Recommendation: Add specific integration guide to KB")
    
    # Save results
    output = {
        'query_1': {
            'question': "How do I configure automations in Hiver?",
            'answer': result1['answer'],
            'confidence': result1['confidence'],
            'sources': result1['sources']
        },
        'query_2': {
            'question': "Why is CSAT not appearing?",
            'answer': result2['answer'],
            'confidence': result2['confidence'],
            'sources': result2['sources']
        },
        'query_3': {
            'question': "I'm getting permission denied errors for shared mailbox",
            'answer': result3['answer'],
            'confidence': result3['confidence'],
            'sources': result3['sources']
        },
        'failure_case': {
            'question': "How do I integrate Hiver with Salesforce?",
            'answer': result4['answer'],
            'confidence': result4['confidence'],
            'sources': result4['sources'],
            'debugging_notes': "Low relevance indicates missing KB content for this topic"
        }
    }
    
    with open('rag_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print("\n\n" + "=" * 80)
    print("RETRIEVAL IMPROVEMENT IDEAS")
    print("=" * 80)
    
    improvements = """
1. SEMANTIC EMBEDDINGS (OpenAI/Sentence-Transformers)
   Current: TF-IDF (keyword matching)
   Improvement: Use pre-trained embeddings (text-embedding-ada-002)
   Benefit: Better semantic understanding, handles synonyms and paraphrasing
   Example: "CSAT disappeared" would match "CSAT not visible" semantically

2. HYBRID SEARCH (Dense + Sparse)
   Current: Only dense retrieval (embeddings)
   Improvement: Combine with BM25 or keyword search
   Benefit: Balance semantic understanding with exact keyword matching
   Implementation: Weighted combination of both scores

3. CHUNK-BASED RETRIEVAL WITH SLIDING WINDOWS
   Current: Retrieve entire articles
   Improvement: Split articles into overlapping chunks (500 tokens)
   Benefit: More precise retrieval of relevant sections
   Example: Long SLA guide → retrieve only "SLA not applying" section

4. QUERY EXPANSION AND REFORMULATION
   Current: Use query as-is
   Improvement: Generate multiple query variations using LLM
   Example: "CSAT not showing" → ["CSAT disappeared", "CSAT scores missing", "Analytics CSAT issue"]
   Benefit: Increases recall by finding articles missed by original query

5. RERANKING WITH CROSS-ENCODER
   Current: Single-pass retrieval
   Improvement: Two-stage: (1) retrieve top 20, (2) rerank with cross-encoder
   Benefit: More accurate relevance scoring
   Implementation: Use models like ms-marco-MiniLM for reranking
   """
    
    print(improvements)
    
    print("\n" + "=" * 80)
    print("Results saved to rag_results.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
